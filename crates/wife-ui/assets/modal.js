(function () {
  "use strict";

  let I18N = {};
  let DATA = null;
  function defaultUiLang() {
    if (DATA && DATA.appearance && DATA.appearance.ui_language) {
      return DATA.appearance.ui_language;
    }
    const nav = String((typeof navigator !== "undefined" && navigator.language) || "").toLowerCase();
    if (nav.startsWith("ja")) return "ja";
    if (nav.startsWith("zh")) return "zh";
    return "en";
  }
  function normalizeLangCode(raw) {
    const code = String(raw || "").trim().toLowerCase();
    if (code.startsWith("ja")) return "ja";
    if (code.startsWith("zh")) return "zh";
    if (code.startsWith("en")) return "en";
    return defaultUiLang();
  }
  let draftState = {
    name: "",
    address: "",
    personality: "",
    scenario: "",
    avatar_data_url: null
  };
  let syncedWizardCharId = "";
  let lastWizardSessionId = null;
  let editState = null;
  let avatarUploadTarget = "active";
  let profileImportTarget = "wizard";

  function resetDraftState() {
    draftState = {
      name: "",
      address: "",
      personality: "",
      scenario: "",
      avatar_data_url: null
    };
    syncedWizardCharId = "";
  }
  let toastTimer = null;
  let activeGlassSelect = null;

  function post(cmd) {
    if (window.ipc && typeof window.ipc.postMessage === "function") {
      window.ipc.postMessage(JSON.stringify(cmd));
    }
  }

  /* Reusable Warm Dusk-Rose Liquid-Glass Dropdown (wife-select) */
  const CHEVRON_SVG =
    '<svg class="wife-select-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<polyline points="6 9 12 15 18 9"></polyline></svg>';
  const CHECK_SVG =
    '<svg class="wife-select-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<polyline points="20 6 9 17 4 12"></polyline></svg>';

  function closeActiveGlassSelect(restoreFocus) {
    if (!activeGlassSelect) return;
    const prev = activeGlassSelect;
    activeGlassSelect = null;
    if (prev.wrap) prev.wrap.classList.remove("open");
    if (prev.trigger) prev.trigger.setAttribute("aria-expanded", "false");
    if (prev.menu && prev.menu.parentNode) {
      prev.menu.parentNode.removeChild(prev.menu);
    }
    if (restoreFocus && prev.trigger && document.body.contains(prev.trigger)) {
      prev.trigger.focus();
    }
  }

  function renderGlassSelectHtml(id, options, selectedValue) {
    const sel = String(selectedValue == null ? "" : selectedValue);
    let currentLabel = "";
    for (let i = 0; i < options.length; i++) {
      if (String(options[i].value) === sel) {
        currentLabel = options[i].label;
        break;
      }
    }
    if (!currentLabel && options.length > 0) {
      currentLabel = options[0].label;
    }
    return '<div class="wife-select" id="' + escapeHtml(id) + '">' +
      '<button type="button" class="wife-select-trigger" aria-haspopup="listbox" aria-expanded="false">' +
      '<span class="wife-select-label">' + escapeHtml(currentLabel) + '</span>' +
      CHEVRON_SVG +
      '</button></div>';
  }

  function mountGlassSelect(root, id, options, selectedValue, onChange) {
    const wrap = root.querySelector("#" + id);
    if (!wrap) return;
    const trigger = wrap.querySelector(".wife-select-trigger");
    const labelEl = wrap.querySelector(".wife-select-label");
    if (!trigger || !labelEl) return;

    let currentVal = String(selectedValue == null ? "" : selectedValue);

    function syncLabel(val) {
      let lbl = "";
      for (let i = 0; i < options.length; i++) {
        if (String(options[i].value) === val) {
          lbl = options[i].label;
          break;
        }
      }
      if (!lbl && options.length > 0) lbl = options[0].label;
      labelEl.textContent = lbl;
    }

    function openMenu(initialFocusOffset) {
      if (activeGlassSelect && activeGlassSelect.wrap === wrap) {
        closeActiveGlassSelect(false);
        return;
      }
      closeActiveGlassSelect(false);

      const menu = document.createElement("div");
      menu.className = "wife-select-menu";
      menu.setAttribute("role", "listbox");

      let selectedIdx = 0;
      for (let i = 0; i < options.length; i++) {
        if (String(options[i].value) === currentVal) {
          selectedIdx = i;
          break;
        }
      }
      let focusIdx = selectedIdx;
      if (typeof initialFocusOffset === "number" && options.length > 0) {
        focusIdx = (selectedIdx + initialFocusOffset + options.length) % options.length;
      }

      const optEls = [];
      options.forEach(function (opt, idx) {
        const val = String(opt.value);
        const isSel = val === currentVal;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wife-select-option" + (isSel ? " selected" : "") + (idx === focusIdx ? " focused" : "");
        btn.setAttribute("role", "option");
        btn.setAttribute("aria-selected", isSel ? "true" : "false");
        btn.innerHTML =
          '<span class="wife-select-option-text">' + escapeHtml(opt.label) + '</span>' +
          (isSel ? CHECK_SVG : "");
        btn.addEventListener("mouseenter", function () {
          setFocus(idx);
        });
        btn.addEventListener("click", function (ev) {
          ev.stopPropagation();
          commitIndex(idx);
        });
        menu.appendChild(btn);
        optEls.push(btn);
      });

      function setFocus(nextIdx) {
        if (optEls.length === 0) return;
        focusIdx = Math.max(0, Math.min(optEls.length - 1, nextIdx));
        optEls.forEach(function (el, i) {
          el.classList.toggle("focused", i === focusIdx);
        });
        if (optEls[focusIdx] && typeof optEls[focusIdx].scrollIntoView === "function") {
          optEls[focusIdx].scrollIntoView({ block: "nearest" });
        }
      }

      function commitIndex(idx) {
        if (idx < 0 || idx >= options.length) return;
        const nextVal = String(options[idx].value);
        const changed = nextVal !== currentVal;
        currentVal = nextVal;
        syncLabel(currentVal);
        closeActiveGlassSelect(true);
        if (changed && typeof onChange === "function") {
          onChange(currentVal);
        }
      }

      menu.style.visibility = "hidden";
      document.body.appendChild(menu);

      const rect = trigger.getBoundingClientRect();
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const margin = 14;
      const menuW = Math.min(Math.max(rect.width, 160), vw - margin * 2);
      const measuredH = Math.min(menu.scrollHeight || 120, 260);
      const spaceBelow = vh - rect.bottom - margin;
      const spaceAbove = rect.top - margin;
      const flipUp = spaceBelow < measuredH && spaceAbove > spaceBelow;

      let left = rect.left;
      if (left + menuW > vw - margin) left = vw - margin - menuW;
      if (left < margin) left = margin;

      const maxH = Math.max(88, Math.min(260, (flipUp ? spaceAbove : spaceBelow) - 6));
      menu.style.maxHeight = maxH + "px";
      const actualH = Math.min(menu.scrollHeight || measuredH, maxH);
      const top = flipUp
        ? Math.max(margin, rect.top - actualH - 6)
        : Math.min(vh - margin - actualH, rect.bottom + 6);

      menu.style.left = Math.round(left) + "px";
      menu.style.top = Math.round(top) + "px";
      menu.style.width = Math.round(menuW) + "px";
      menu.classList.toggle("open-up", flipUp);
      menu.style.visibility = "";

      wrap.classList.add("open");
      trigger.setAttribute("aria-expanded", "true");

      activeGlassSelect = {
        wrap: wrap,
        trigger: trigger,
        menu: menu,
        moveFocus: function (delta) {
          if (optEls.length === 0) return;
          setFocus((focusIdx + delta + optEls.length) % optEls.length);
        },
        focusEdge: function (last) {
          if (optEls.length === 0) return;
          setFocus(last ? optEls.length - 1 : 0);
        },
        commitFocused: function () {
          commitIndex(focusIdx);
        }
      };

      requestAnimationFrame(function () {
        if (activeGlassSelect && activeGlassSelect.menu === menu) {
          menu.classList.add("visible");
          if (optEls[focusIdx]) optEls[focusIdx].scrollIntoView({ block: "nearest" });
        }
      });
    }

    trigger.addEventListener("click", function (ev) {
      ev.stopPropagation();
      openMenu();
    });
    trigger.addEventListener("keydown", function (ev) {
      if (activeGlassSelect && activeGlassSelect.wrap === wrap) {
        if (ev.key === "ArrowDown") {
          ev.preventDefault();
          activeGlassSelect.moveFocus(1);
        } else if (ev.key === "ArrowUp") {
          ev.preventDefault();
          activeGlassSelect.moveFocus(-1);
        } else if (ev.key === "Home") {
          ev.preventDefault();
          activeGlassSelect.focusEdge(false);
        } else if (ev.key === "End") {
          ev.preventDefault();
          activeGlassSelect.focusEdge(true);
        } else if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          activeGlassSelect.commitFocused();
        } else if (ev.key === "Escape") {
          ev.preventDefault();
          ev.stopPropagation();
          closeActiveGlassSelect(true);
        } else if (ev.key === "Tab") {
          closeActiveGlassSelect(false);
        }
      } else if (ev.key === "ArrowDown" || ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openMenu(ev.key === "ArrowDown" ? 1 : null);
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        openMenu(-1);
      }
    });
  }

  document.addEventListener("pointerdown", function (ev) {
    if (!activeGlassSelect) return;
    if (
      (activeGlassSelect.wrap && activeGlassSelect.wrap.contains(ev.target)) ||
      (activeGlassSelect.menu && activeGlassSelect.menu.contains(ev.target))
    ) {
      return;
    }
    closeActiveGlassSelect(false);
  }, true);

  document.addEventListener("scroll", function (ev) {
    if (!activeGlassSelect) return;
    if (activeGlassSelect.menu && activeGlassSelect.menu.contains(ev.target)) return;
    closeActiveGlassSelect(false);
  }, true);

  window.addEventListener("resize", function () {
    closeActiveGlassSelect(false);
  });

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

  function showToast(msg) {
    if (!msg) return;
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { el.classList.remove("show"); }, 2600);
  }

  function buildWifeIconSvg(variant, uid) {
    const isLight = variant === "light";
    if (isLight) {
      return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" fill="none">' +
        '<defs>' +
        '<linearGradient id="' + uid + '_bg" x1="76" y1="28" x2="436" y2="488" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#FFFBF9"/><stop offset="52%" stop-color="#FCF4F3"/><stop offset="100%" stop-color="#F2E4E6"/></linearGradient>' +
        '<linearGradient id="' + uid + '_rim" x1="48" y1="24" x2="464" y2="488" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.95"/><stop offset="48%" stop-color="#DA92A8" stop-opacity="0.34"/><stop offset="100%" stop-color="#8E64B5" stop-opacity="0.24"/></linearGradient>' +
        '<radialGradient id="' + uid + '_glow" cx="256" cy="256" r="144" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#F2A99E" stop-opacity="0.22"/><stop offset="50%" stop-color="#DA7E9A" stop-opacity="0.09"/><stop offset="100%" stop-color="#8E64B5" stop-opacity="0"/></radialGradient>' +
        '<linearGradient id="' + uid + '_mark" x1="256" y1="92" x2="256" y2="424" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#E2887D"/><stop offset="52%" stop-color="#D46B84"/><stop offset="100%" stop-color="#8E64B5"/></linearGradient>' +
        '</defs>' +
        '<rect x="16" y="16" width="480" height="480" rx="112" fill="url(#' + uid + '_bg)"/>' +
        '<rect x="17" y="17" width="478" height="478" rx="111" stroke="url(#' + uid + '_rim)" stroke-width="2.5"/>' +
        '<circle cx="256" cy="256" r="144" fill="url(#' + uid + '_glow)"/>' +
        '<path d="M 191.1 103.2 A 166 166 0 0 0 199.2 412.0" stroke="url(#' + uid + '_mark)" stroke-width="26" stroke-linecap="round"/>' +
        '<path d="M 320.9 103.2 A 166 166 0 0 1 312.8 412.0" stroke="url(#' + uid + '_mark)" stroke-width="26" stroke-linecap="round"/>' +
        '<rect x="156" y="226" width="24" height="60" rx="12" fill="url(#' + uid + '_mark)"/>' +
        '<rect x="199.5" y="195" width="25" height="122" rx="12.5" fill="url(#' + uid + '_mark)"/>' +
        '<rect x="243" y="158" width="26" height="196" rx="13" fill="url(#' + uid + '_mark)"/>' +
        '<rect x="287.5" y="195" width="25" height="122" rx="12.5" fill="url(#' + uid + '_mark)"/>' +
        '<rect x="332" y="226" width="24" height="60" rx="12" fill="url(#' + uid + '_mark)"/>' +
        '</svg>';
    }
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" fill="none">' +
      '<defs>' +
      '<linearGradient id="' + uid + '_bg" x1="88" y1="36" x2="432" y2="484" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#291E30"/><stop offset="48%" stop-color="#1E1625"/><stop offset="100%" stop-color="#150F1C"/></linearGradient>' +
      '<linearGradient id="' + uid + '_rim" x1="64" y1="24" x2="448" y2="488" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#FFCEC0" stop-opacity="0.30"/><stop offset="45%" stop-color="#EB89AD" stop-opacity="0.10"/><stop offset="100%" stop-color="#AE7FE0" stop-opacity="0.22"/></linearGradient>' +
      '<radialGradient id="' + uid + '_glow" cx="256" cy="256" r="146" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#F7B6A2" stop-opacity="0.28"/><stop offset="45%" stop-color="#EB89AD" stop-opacity="0.12"/><stop offset="100%" stop-color="#AE7FE0" stop-opacity="0"/></radialGradient>' +
      '<linearGradient id="' + uid + '_mark" x1="256" y1="92" x2="256" y2="424" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#F7B6A2"/><stop offset="52%" stop-color="#EB89AD"/><stop offset="100%" stop-color="#AE7FE0"/></linearGradient>' +
      '</defs>' +
      '<rect x="16" y="16" width="480" height="480" rx="112" fill="url(#' + uid + '_bg)"/>' +
      '<rect x="17" y="17" width="478" height="478" rx="111" stroke="url(#' + uid + '_rim)" stroke-width="2"/>' +
      '<circle cx="256" cy="256" r="146" fill="url(#' + uid + '_glow)"/>' +
      '<path d="M 191.1 103.2 A 166 166 0 0 0 199.2 412.0" stroke="url(#' + uid + '_mark)" stroke-width="26" stroke-linecap="round"/>' +
      '<path d="M 320.9 103.2 A 166 166 0 0 1 312.8 412.0" stroke="url(#' + uid + '_mark)" stroke-width="26" stroke-linecap="round"/>' +
      '<rect x="156" y="226" width="24" height="60" rx="12" fill="url(#' + uid + '_mark)"/>' +
      '<rect x="199.5" y="195" width="25" height="122" rx="12.5" fill="url(#' + uid + '_mark)"/>' +
      '<rect x="243" y="158" width="26" height="196" rx="13" fill="url(#' + uid + '_mark)"/>' +
      '<rect x="287.5" y="195" width="25" height="122" rx="12.5" fill="url(#' + uid + '_mark)"/>' +
      '<rect x="332" y="226" width="24" height="60" rx="12" fill="url(#' + uid + '_mark)"/>' +
      '</svg>';
  }

  function buildEmptyPortraitHtml(sizePx) {
    const iconSz = Math.max(18, Math.round((sizePx || 56) * 0.44));
    return '<div class="empty-portrait-glyph">' +
      '<svg width="' + iconSz + '" height="' + iconSz + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">' +
      '<circle cx="12" cy="8.5" r="3.6"></circle>' +
      '<path d="M5.5 19.2c1.2-3.2 3.8-4.7 6.5-4.7s5.3 1.5 6.5 4.7"></path>' +
      '</svg></div>';
  }

  function renderAvatarHtml(url, sz) {
    if (url) return '<img src="' + url + '" alt="">';
    return buildEmptyPortraitHtml(sz);
  }

  function buildQrMatrixSvg(matrix) {
    if (!Array.isArray(matrix) || matrix.length === 0) return "";
    const n = matrix.length;
    const cell = 6;
    const pad = 2;
    const dim = (n + pad * 2) * cell;
    let rects = "";
    for (let y = 0; y < n; y++) {
      const row = matrix[y];
      if (!Array.isArray(row)) continue;
      for (let x = 0; x < row.length; x++) {
        if (row[x]) {
          rects += '<rect x="' + ((x + pad) * cell) + '" y="' + ((y + pad) * cell) + '" width="' + cell + '" height="' + cell + '" fill="#1B1420"/>';
        }
      }
    }
    return '<svg width="164" height="164" viewBox="0 0 ' + dim + ' ' + dim + '" style="border-radius:12px;background:#FFF8F6;flex-shrink:0;">' + rects + '</svg>';
  }

  /* Circular Photo Cropper */
  const cropState = { img: null, zoom: 1, offsetX: 0, offsetY: 0, dragging: false, startX: 0, startY: 0 };
  const elCropOverlay = document.getElementById("cropOverlay");
  const elCropCanvas = document.getElementById("cropCanvas");
  const elCropViewport = document.getElementById("cropViewport");
  const elCropZoom = document.getElementById("cropZoomSlider");
  const elCropZoomVal = document.getElementById("cropZoomVal");

  function drawCropCanvas() {
    if (!cropState.img) return;
    const ctx = elCropCanvas.getContext("2d");
    const size = elCropCanvas.width;
    ctx.clearRect(0, 0, size, size);
    const img = cropState.img;
    const baseScale = Math.max(size / img.naturalWidth, size / img.naturalHeight);
    const scale = baseScale * cropState.zoom;
    const drawW = img.naturalWidth * scale;
    const drawH = img.naturalHeight * scale;
    const maxOffX = Math.max(0, (drawW - size) / 2);
    const maxOffY = Math.max(0, (drawH - size) / 2);
    cropState.offsetX = Math.max(-maxOffX, Math.min(maxOffX, cropState.offsetX));
    cropState.offsetY = Math.max(-maxOffY, Math.min(maxOffY, cropState.offsetY));
    ctx.drawImage(img, (size - drawW) / 2 + cropState.offsetX, (size - drawH) / 2 + cropState.offsetY, drawW, drawH);
  }

  function openPhotoCropper(dataUrl) {
    document.getElementById("cropTitle").textContent = t("modal.crop_title");
    document.getElementById("cropSub").textContent = t("modal.crop_sub");
    document.getElementById("cropZoomLabel").textContent = t("modal.crop_zoom");
    document.getElementById("btnCancelCrop").textContent = t("modal.crop_rechoose");
    document.getElementById("btnApplyCrop").textContent = t("modal.crop_apply");

    const img = new Image();
    img.onload = function () {
      cropState.img = img;
      cropState.zoom = 1;
      cropState.offsetX = 0;
      cropState.offsetY = 0;
      elCropZoom.value = "100";
      elCropZoomVal.textContent = "1.0x";
      elCropOverlay.classList.add("open");
      drawCropCanvas();
    };
    img.src = dataUrl;
  }

  function closePhotoCropper() {
    elCropOverlay.classList.remove("open");
    cropState.img = null;
  }

  function triggerAvatarPicker(target) {
    avatarUploadTarget = target || "active";
    document.getElementById("avatarFileInput").click();
  }

  elCropViewport.addEventListener("pointerdown", function (e) {
    cropState.dragging = true;
    cropState.startX = e.clientX - cropState.offsetX;
    cropState.startY = e.clientY - cropState.offsetY;
    elCropViewport.setPointerCapture(e.pointerId);
  });
  elCropViewport.addEventListener("pointermove", function (e) {
    if (!cropState.dragging) return;
    cropState.offsetX = e.clientX - cropState.startX;
    cropState.offsetY = e.clientY - cropState.startY;
    drawCropCanvas();
  });
  elCropViewport.addEventListener("pointerup", function (e) {
    cropState.dragging = false;
    try { elCropViewport.releasePointerCapture(e.pointerId); } catch (_e) {}
  });
  elCropZoom.addEventListener("input", function () {
    cropState.zoom = Number(elCropZoom.value) / 100;
    elCropZoomVal.textContent = cropState.zoom.toFixed(1) + "x";
    drawCropCanvas();
  });
  document.getElementById("btnCloseCrop").addEventListener("click", closePhotoCropper);
  document.getElementById("btnCancelCrop").addEventListener("click", function () {
    closePhotoCropper();
    triggerAvatarPicker(avatarUploadTarget);
  });
  document.getElementById("btnApplyCrop").addEventListener("click", function () {
    if (!cropState.img) return;
    const out = document.createElement("canvas");
    out.width = 256;
    out.height = 256;
    out.getContext("2d").drawImage(elCropCanvas, 0, 0, 256, 256);
    const croppedUrl = out.toDataURL("image/png");
    if (avatarUploadTarget === "wizard") {
      draftState.avatar_data_url = croppedUrl;
    }
    post({ type: "upload_avatar_data_url", data_url: croppedUrl, target: avatarUploadTarget });
    closePhotoCropper();
  });

  document.getElementById("avatarFileInput").addEventListener("change", function (e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function () { openPhotoCropper(String(reader.result || "")); };
    reader.readAsDataURL(file);
    e.target.value = "";
  });

  document.getElementById("profileImportInput").addEventListener("change", function (e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function () {
      const rawText = String(reader.result || "");
      try {
        const obj = JSON.parse(rawText);
        if (obj && obj.schema_version === 6 && obj.runtime_persona) {
          const isSettings = profileImportTarget === "settings";
          const isCreated = Boolean(DATA && DATA.wizard && DATA.wizard.draft && DATA.wizard.draft.created);
          const pendingAvatar = (isSettings || isCreated) ? null : draftState.avatar_data_url;
          if (isSettings) {
            editState = null;
          } else {
            draftState.avatar_data_url = null;
          }
          post({
            type: "import_character_card",
            card_json: rawText,
            replace_active: isSettings,
            avatar_data_url: pendingAvatar
          });
          return;
        }
        const target = profileImportTarget === "settings" && editState ? editState : draftState;
        if (obj.name) target.name = String(obj.name);
        if (obj.address) target.address = String(obj.address);
        if (obj.user_notes && obj.user_notes.personality) {
          target.personality = String(obj.user_notes.personality);
        } else if (obj.character_profile || obj.personality) {
          target.personality = String(obj.character_profile || obj.personality);
        }
        if (obj.user_notes && obj.user_notes.scenario) {
          target.scenario = String(obj.user_notes.scenario);
        } else if (obj.scenario) {
          target.scenario = String(obj.scenario);
        }
        renderAll();
      } catch (_err) {
        showToast(t("profile.card_format_error"));
      }
    };
    reader.readAsText(file);
    e.target.value = "";
  });

  /* Header drag & close */
  document.getElementById("modalHeader").addEventListener("pointerdown", function (e) {
    if (e.button !== 0 || e.target.closest("button")) return;
    post({ type: "drag_modal" });
  });
  document.getElementById("btnCloseModal").addEventListener("click", function () {
    post({ type: "close_modal" });
  });
  document.getElementById("btnRedetect").addEventListener("click", function () {
    post({ type: "redetect_devices" });
  });

  window.addEventListener("keydown", function (e) {
    if (activeGlassSelect) {
      if (e.key === "Escape") {
        e.preventDefault();
        closeActiveGlassSelect(true);
        return;
      }
      if (e.key === "ArrowDown") {
        e.preventDefault();
        activeGlassSelect.moveFocus(1);
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        activeGlassSelect.moveFocus(-1);
        return;
      }
      if (e.key === "Enter") {
        e.preventDefault();
        activeGlassSelect.commitFocused();
        return;
      }
    }
    if (e.key === "Escape") {
      if (elCropOverlay.classList.contains("open")) closePhotoCropper();
      else post({ type: "close_modal" });
    }
  });

  /* Shared Model Readiness & Resumable Download Rows */
  function renderHardwareRecHtml(models) {
    const rec = models && models.hardware_recommendation;
    if (!rec || !rec.summary) return "";
    const cls = rec.meets_minimum ? "ok" : "warn";
    return '<div class="row"><span class="badge ' + cls + '">' + escapeHtml(rec.summary) + '</span></div>';
  }

  function renderModelSlotsHtml(models) {
    const slots = (models && models.slots) || [];
    return slots.map(function (m) {
      let badge = '<span class="badge warn">' + escapeHtml(t("onboarding.models_missing")) + '</span>';
      let btn = '<button class="btn small soft" data-mdl="' + escapeHtml(m.slot_id) + '" type="button">' + escapeHtml(t("onboarding.models_download_one")) + '</button>';
      if (m.status === "ready") {
        badge = '<span class="badge ok">' + escapeHtml(t("onboarding.models_ready")) + '</span>';
        btn = '';
      } else if (m.status === "downloading") {
        badge = '<span class="badge accent">' + escapeHtml(t("onboarding.models_downloading", { percent: m.pct })) + '</span>';
        btn = '<button class="btn small" data-mpause="' + escapeHtml(m.slot_id) + '" type="button">' + escapeHtml(t("onboarding.models_pause")) + '</button>';
      } else if (m.status === "paused") {
        badge = '<span class="badge warn">' + escapeHtml(t("onboarding.models_paused")) + ' ' + m.pct + '%</span>';
        btn = '<button class="btn small primary" data-mdl="' + escapeHtml(m.slot_id) + '" type="button">' + escapeHtml(t("onboarding.models_resume")) + '</button>';
      } else if (m.status === "error") {
        badge = '<span class="badge warn">' + escapeHtml(t("onboarding.models_error")) + '</span>';
        btn = '<button class="btn small soft" data-mdl="' + escapeHtml(m.slot_id) + '" type="button">' + escapeHtml(t("onboarding.models_retry")) + '</button>';
      }
      const recBadge = m.recommended
        ? '<span class="badge ok">' + escapeHtml(t("onboarding.hw_recommended_badge")) + '</span>'
        : '';
      const prog = m.status !== "ready" && m.status !== "missing"
        ? '<div class="progress-track"><div class="progress-fill" style="width:' + m.pct + '%;"></div></div>'
        : '';
      return '<div class="slot-row"><div style="min-width:0;">' +
        '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">' +
        '<strong style="font-size:12.5px;">' + escapeHtml(m.name) + '</strong>' + recBadge + badge +
        (m.size_label ? '<span style="font-size:11px;color:var(--text-muted);">' + escapeHtml(m.size_label) + '</span>' : '') +
        '</div>' +
        '<div class="row-desc">' + escapeHtml(m.desc) + '</div>' + prog +
        '</div><div>' + btn + '</div></div>';
    }).join("");
  }

  function bindModelSlotButtons(root) {
    root.querySelectorAll("[data-mdl]").forEach(function (b) {
      b.addEventListener("click", function () {
        post({ type: "model_download_slot", slot_id: b.dataset.mdl });
      });
    });
    root.querySelectorAll("[data-mpause]").forEach(function (b) {
      b.addEventListener("click", function () {
        post({ type: "model_pause_slot", slot_id: b.dataset.mpause });
      });
    });
  }

  /* 7-Tab Settings Renderer */
  const SETTINGS_TABS = [
    { id: "character", key: "modal.tab_character" },
    { id: "appearance", key: "modal.tab_appearance" },
    { id: "audio", key: "modal.tab_audio" },
    { id: "perf", key: "modal.tab_perf" },
    { id: "perception", key: "modal.tab_perception" },
    { id: "space", key: "modal.tab_space" },
    { id: "resources", key: "modal.tab_resources" }
  ];

  function renderSettings() {
    document.getElementById("modalTitle").textContent = t("settings.title");
    document.getElementById("modalSub").textContent = t("modal.subtitle");
    const btnRedetect = document.getElementById("btnRedetect");
    const showRedetect = DATA.settings_tab === "audio" || DATA.settings_tab === "perf" || DATA.settings_tab === "resources";
    btnRedetect.textContent = t("settings.redetect");
    btnRedetect.style.display = showRedetect ? "inline-flex" : "none";

    const nav = document.getElementById("settingsNav");
    nav.innerHTML = SETTINGS_TABS.map(function (tab) {
      return '<button class="s-nav-btn ' + (DATA.settings_tab === tab.id ? 'active' : '') + '" data-tab="' + tab.id + '" type="button">' + escapeHtml(t(tab.key)) + '</button>';
    }).join("");
    nav.querySelectorAll(".s-nav-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        closeActiveGlassSelect(false);
        post({ type: "set_settings_tab", tab: b.dataset.tab });
      });
    });

    const pane = document.getElementById("settingsPane");
    const scrollTop = pane.scrollTop;
    const tab = DATA.settings_tab;
    if (tab === "character") renderTabCharacter(pane);
    else if (tab === "appearance") renderTabAppearance(pane);
    else if (tab === "audio") renderTabAudio(pane);
    else if (tab === "perf") renderTabPerf(pane);
    else if (tab === "perception") renderTabPerception(pane);
    else if (tab === "space") renderTabSpace(pane);
    else if (tab === "resources") renderTabResources(pane);
    pane.scrollTop = scrollTop;
  }

  function renderCardCompileBadgeHtml(status) {
    if (status === "compiling") {
      return '<span class="badge accent">' + escapeHtml(t("profile.card_compiling")) + '</span>';
    }
    if (status === "pending") {
      return '<span class="badge">' + escapeHtml(t("profile.card_pending")) + '</span>';
    }
    if (status === "failed") {
      return '<span class="badge warn">' + escapeHtml(t("profile.card_compile_failed")) + '</span>';
    }
    return '<span class="badge ok">' + escapeHtml(t("profile.card_ready")) + '</span>';
  }

  function renderTabCharacter(pane) {
    const ch = DATA.character;
    if (!editState || editState.id !== ch.id) {
      editState = {
        id: ch.id,
        name: ch.name || "",
        address: ch.address || "",
        personality: ch.personality || "",
        scenario: ch.scenario || ""
      };
    }

    pane.innerHTML =
      '<div class="sec-title">' + escapeHtml(t("main.your_characters")) + '</div>' +
      '<div class="card">' +
        '<div class="row">' +
          '<div><div class="row-label">' + escapeHtml(t("main.current_companion")) + ': ' + escapeHtml(ch.display_name) + '</div>' +
          '<div class="row-desc">' + escapeHtml(t("main.days_and_memories", { days: DATA.days_together, count: DATA.memories.length })) + '</div></div>' +
          '<div style="display:flex;gap:8px;flex-wrap:wrap;">' +
            '<button class="btn small soft" id="btnWakeToggle" type="button">' + escapeHtml(DATA.awake ? t("main.let_her_rest") : t("main.wake_her")) + '</button>' +
            '<button class="btn small" id="btnOpenInspector" type="button">' + escapeHtml(t("main.what_she_thinks")) + '</button>' +
            '<button class="btn small soft" id="sNewCharBtn" type="button">' + escapeHtml(t("modal.ctx_new_char")) + '</button>' +
          '</div>' +
        '</div>' +
        '<div class="grid-3">' +
          DATA.characters.map(function (c) {
            return '<div class="char-card ' + (c.active ? 'active' : '') + '" data-cid="' + escapeHtml(c.id) + '">' +
              '<div class="char-mini-av">' + renderAvatarHtml(c.avatar_url, 42) + '</div>' +
              '<div style="min-width:0;"><div style="font-size:13.5px;font-weight:600;">' + escapeHtml(c.name) + '</div>' +
              '<div class="row-desc">' + escapeHtml(t("language.ja")) + '</div></div></div>';
          }).join("") +
        '</div>' +
      '</div>' +

      '<div class="row" style="align-items:center;margin-top:4px;">' +
        '<div class="sec-title" style="margin:0;">' + escapeHtml(t("profile.section_basic")) + '</div>' +
        '<div style="display:flex;align-items:center;gap:8px;">' +
          renderCardCompileBadgeHtml(ch.card_compile_status) +
          '<button class="btn small" id="sImportJsonBtn" type="button">' + escapeHtml(t("profile.import_json")) + '</button>' +
        '</div>' +
      '</div>' +
      '<div class="card">' +
        '<div class="row" style="justify-content:flex-start;gap:16px;">' +
          '<div class="portrait-upload-frame ' + (ch.avatar_url ? 'has-photo' : '') + '" id="sUploadAvatarBtn" style="width:78px;height:78px;">' +
            renderAvatarHtml(ch.avatar_url, 78) +
          '</div>' +
          '<div class="row-col" style="flex:1;">' +
            '<div class="row-label">' + escapeHtml(t("profile.choose_avatar")) + '</div>' +
            '<div class="row-desc">' + escapeHtml(t("onboarding.create_photo_hint")) + '</div>' +
            '<div><button class="btn small soft" id="sPickPhotoBtn" type="button">' + escapeHtml(ch.avatar_url ? t("onboarding.create_photo_change") : t("onboarding.create_photo_btn")) + '</button></div>' +
          '</div>' +
        '</div>' +
        '<div class="divider"></div>' +
        '<div class="grid-2">' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("character.name")) + '</label><input class="field-input" id="edName" value="' + escapeHtml(editState.name) + '" placeholder="' + escapeHtml(t("onboarding.create_name_placeholder")) + '"></div>' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("profile.address_label")) + '</label><input class="field-input" id="edAddr" value="' + escapeHtml(editState.address) + '" placeholder="' + escapeHtml(t("onboarding.create_addr_placeholder")) + '"></div>' +
        '</div>' +
        '<div class="row-col"><label class="row-label">' + escapeHtml(t("profile.section_persona")) + '</label><textarea class="field-textarea" id="edPersonality" placeholder="' + escapeHtml(t("onboarding.create_persona_placeholder")) + '">' + escapeHtml(editState.personality) + '</textarea></div>' +
        '<div class="row-col"><label class="row-label">' + escapeHtml(t("profile.scenario_label")) + '</label><textarea class="field-textarea" id="edScenario" placeholder="' + escapeHtml(t("onboarding.create_scenario_placeholder")) + '">' + escapeHtml(editState.scenario) + '</textarea></div>' +
        '<div class="row"><span></span><button class="btn small primary" id="btnSaveChar" type="button">' + escapeHtml(t("main.save_character")) + '</button></div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("main.rules_title")) + '</div>' +
      '<div class="card">' +
        '<div class="row-desc">' + escapeHtml(DATA.policy_summary.headline) + '</div>' +
        '<div style="display:flex;gap:8px;">' +
          '<input class="field-input" id="newReqInput" style="flex:1;" placeholder="' + escapeHtml(t("main.rules_hint")) + '">' +
          '<button class="btn primary small" id="btnAddReq" type="button">' + escapeHtml(t("main.remember_btn")) + '</button>' +
        '</div>' +
        DATA.requirements.map(function (r) {
          const propBtns = r.has_proposal
            ? '<button class="btn small" data-decid="' + r.id + '" data-acc="0" type="button">' + escapeHtml(t("main.rule_keep_protection")) + '</button>' +
              '<button class="btn small primary" data-decid="' + r.id + '" data-acc="1" type="button">' + escapeHtml(t("main.rule_confirm_change")) + '</button>'
            : '';
          return '<div class="row" style="padding:8px 10px;border-radius:10px;background:var(--input-bg);">' +
            '<div style="flex:1;min-width:0;"><span style="font-size:12.5px;">' + escapeHtml(r.content) + '</span> ' +
            '<span class="badge">' + escapeHtml(r.from_chat ? t("main.rule_from_chat") : t("main.rule_manual")) + '</span></div>' +
            '<div style="display:flex;gap:6px;">' + propBtns +
            '<button class="btn small" data-delreq="' + r.id + '" type="button">' + escapeHtml(t("common.remove")) + '</button></div></div>';
        }).join("") +
        '<div class="divider"></div>' +
        DATA.policy_summary.items.map(function (it) {
          return '<div style="font-size:12px;"><strong style="color:var(--accent-warm);">' + escapeHtml(it.category) + '</strong> &middot; <span style="color:var(--text-muted);">' + escapeHtml(it.text) + '</span></div>';
        }).join("") +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("main.long_term_mem")) + '</div>' +
      '<div class="card">' +
        (DATA.memories.length === 0
          ? '<div class="row-desc">' + escapeHtml(t("main.long_term_mem_empty")) + '</div>'
          : DATA.memories.slice(0, 12).map(function (m) {
              return '<div style="display:flex;gap:8px;align-items:flex-start;padding:7px 10px;border-radius:10px;background:var(--input-bg);font-size:12.5px;">' +
                '<span class="badge accent">' + escapeHtml(m.kind) + '</span><span>' + escapeHtml(m.content) + '</span></div>';
            }).join("")) +
      '</div>';

    pane.querySelector("#btnWakeToggle").addEventListener("click", function () { post({ type: "toggle_wake" }); });
    pane.querySelector("#btnOpenInspector").addEventListener("click", function () { post({ type: "open_modal", mode: "inspector" }); });
    pane.querySelector("#sNewCharBtn").addEventListener("click", function () {
      resetDraftState();
      post({ type: "open_modal", mode: "wizard", step: "create" });
    });
    pane.querySelector("#sImportJsonBtn").addEventListener("click", function () {
      profileImportTarget = "settings";
      document.getElementById("profileImportInput").click();
    });
    pane.querySelectorAll(".char-card").forEach(function (card) {
      card.addEventListener("click", function () { post({ type: "switch_character", char_id: card.dataset.cid }); });
    });
    pane.querySelector("#sUploadAvatarBtn").addEventListener("click", function () { triggerAvatarPicker("active"); });
    pane.querySelector("#sPickPhotoBtn").addEventListener("click", function () { triggerAvatarPicker("active"); });
    pane.querySelector("#edName").addEventListener("input", function (e) { editState.name = e.target.value; });
    pane.querySelector("#edAddr").addEventListener("input", function (e) { editState.address = e.target.value; });
    pane.querySelector("#edScenario").addEventListener("input", function (e) { editState.scenario = e.target.value; });
    pane.querySelector("#edPersonality").addEventListener("input", function (e) { editState.personality = e.target.value; });
    pane.querySelector("#btnSaveChar").addEventListener("click", function () {
      post({
        type: "update_character_profile",
        name: editState.name,
        address: editState.address,
        personality: editState.personality,
        scenario: editState.scenario
      });
    });
    pane.querySelector("#btnAddReq").addEventListener("click", function () {
      const v = pane.querySelector("#newReqInput").value.trim();
      if (v) post({ type: "add_requirement", text: v });
    });
    pane.querySelectorAll("[data-delreq]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "remove_requirement", id: Number(b.dataset.delreq) }); });
    });
    pane.querySelectorAll("[data-decid]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "decide_requirement", id: Number(b.dataset.decid), accept: b.dataset.acc === "1" }); });
    });
  }

  function renderTabAppearance(pane) {
    const ap = DATA.appearance;
    const hk = DATA.hotkeys;
    const isDark = DATA.theme === "dark";
    pane.innerHTML =
      '<div class="sec-title">' + escapeHtml(t("settings.theme_section")) + '</div>' +
      '<div class="card">' +
        '<div class="row">' +
          '<div class="row-label">' + escapeHtml(t("settings.theme_mode")) + '</div>' +
          '<div class="seg-group" id="themeModeSeg">' +
            '<button class="seg-btn ' + (DATA.theme_mode === "system" ? "active" : "") + '" data-tm="system" type="button">' + escapeHtml(t("settings.theme_system")) + '</button>' +
            '<button class="seg-btn ' + (DATA.theme_mode === "light" ? "active" : "") + '" data-tm="light" type="button">' + escapeHtml(t("settings.theme_light")) + '</button>' +
            '<button class="seg-btn ' + (DATA.theme_mode === "dark" ? "active" : "") + '" data-tm="dark" type="button">' + escapeHtml(t("settings.theme_dark")) + '</button>' +
          '</div>' +
        '</div>' +
        '<div class="divider"></div>' +
        '<div class="icon-preview-grid">' +
          '<div class="icon-preview-tile ' + (isDark ? 'active' : '') + '">' + buildWifeIconSvg("dark", "sd") +
            '<div><div class="row-label">' + escapeHtml(t("settings.icon_dark_label")) + '</div>' + (isDark ? '<div class="row-desc">' + escapeHtml(t("modal.icon_active_badge")) + '</div>' : '') + '</div></div>' +
          '<div class="icon-preview-tile ' + (!isDark ? 'active' : '') + '">' + buildWifeIconSvg("light", "sl") +
            '<div><div class="row-label">' + escapeHtml(t("settings.icon_light_label")) + '</div>' + (!isDark ? '<div class="row-desc">' + escapeHtml(t("modal.icon_active_badge")) + '</div>' : '') + '</div></div>' +
        '</div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("settings.glass_section")) + '</div>' +
      '<div class="card">' +
        '<div class="row"><div><div class="row-label">' + escapeHtml(t("settings.mouse_invisible")) + '</div><div class="row-desc">' + escapeHtml(t("settings.mouse_invisible_desc")) + '</div></div>' +
          '<div class="toggle ' + (ap.mouse_invisible ? 'on' : '') + '" id="tgMouseInvisible"></div></div>' +
        '<div class="divider"></div>' +
        '<div class="row"><div><div class="row-label">' + escapeHtml(t("settings.reposition_label")) + '</div><div class="row-desc">' + escapeHtml(t("settings.reposition_desc")) + '</div></div>' +
          '<button class="btn small ' + (ap.reposition_mode ? 'primary' : 'soft') + '" id="btnToggleReposition" type="button">' + escapeHtml(ap.reposition_mode ? t("settings.reposition_lock") : t("settings.reposition_start")) + '</button></div>' +
        '<div class="divider"></div>' +
        '<div class="row-col"><div class="row"><span class="row-label">' + escapeHtml(t("settings.glass_idle_opacity")) + '</span><span class="slider-val" id="vIdleOp">' + Math.round(ap.idle_opacity * 100) + '%</span></div>' +
          '<div class="slider-row"><input type="range" id="sIdleOp" min="15" max="100" value="' + Math.round(ap.idle_opacity * 100) + '"></div></div>' +
        '<div class="divider"></div>' +
        '<div class="row-col"><div class="row"><span class="row-label">' + escapeHtml(t("settings.glass_active_opacity")) + '</span><span class="slider-val" id="vActiveOp">' + Math.round(ap.active_opacity * 100) + '%</span></div>' +
          '<div class="slider-row"><input type="range" id="sActiveOp" min="50" max="100" value="' + Math.round(ap.active_opacity * 100) + '"></div></div>' +
        '<div class="divider"></div>' +
        '<div class="row-col"><div class="row"><span class="row-label">' + escapeHtml(t("settings.glass_her_clarity")) + '</span><span class="slider-val" id="vHerOp">' + Math.round(ap.her_text_opacity * 100) + '%</span></div>' +
          '<div class="slider-row"><input type="range" id="sHerOp" min="88" max="100" value="' + Math.round(ap.her_text_opacity * 100) + '"></div></div>' +
        '<div class="divider"></div>' +
        '<div class="row-col"><div class="row"><span class="row-label">' + escapeHtml(t("modal.glass_blur")) + '</span><span class="slider-val" id="vBlur">' + ap.glass_blur + 'px</span></div>' +
          '<div class="slider-row"><input type="range" id="sBlur" min="8" max="36" value="' + ap.glass_blur + '"></div></div>' +
        '<div class="divider"></div>' +
        '<div class="row"><div class="row-label">' + escapeHtml(t("settings.glass_collapse_delay")) + '</div><div class="seg-group" id="delaySeg">' +
          [5, 10, 20, 0].map(function (sec) {
            const lbl = sec === 0 ? t("settings.glass_collapse_never") : t("settings.glass_collapse_secs", { secs: sec });
            return '<button class="seg-btn ' + (ap.collapse_delay_secs === sec ? 'active' : '') + '" data-sec="' + sec + '" type="button">' + escapeHtml(lbl) + '</button>';
          }).join("") + '</div></div>' +
        '<div class="divider"></div>' +
        '<div class="row"><div class="row-label">' + escapeHtml(t("settings.glass_avatar_size")) + '</div><div class="seg-group" id="sizeSeg">' +
          [{ px: 48, k: "modal.size_small" }, { px: 56, k: "modal.size_medium" }, { px: 68, k: "modal.size_large" }].map(function (it) {
            return '<button class="seg-btn ' + (Math.round(ap.avatar_size) === it.px ? 'active' : '') + '" data-sz="' + it.px + '" type="button">' + escapeHtml(t(it.k)) + '</button>';
          }).join("") + '</div></div>' +
        '<div class="divider"></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("spotlight.show_thought")) + '</span><div class="toggle ' + (ap.show_thought ? 'on' : '') + '" id="tgThought"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.reply_subtitles")) + '</span><div class="toggle ' + (ap.reply_subtitles ? 'on' : '') + '" id="tgReplySub"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.voice_subtitles")) + '</span><div class="toggle ' + (ap.voice_subtitles ? 'on' : '') + '" id="tgVoiceSub"></div></div>' +
        '<div class="divider"></div>' +
        '<div class="row"><div><div class="row-label">' + escapeHtml(t("settings.ui_language")) + '</div><div class="row-desc">' + escapeHtml(t("settings.ui_language_hint")) + '</div></div>' +
          '<div class="seg-group" id="uiLangSeg">' +
            '<button class="seg-btn ' + (DATA.ui_language === "zh" ? "active" : "") + '" data-l="zh" type="button">ZH</button>' +
            '<button class="seg-btn ' + (DATA.ui_language === "ja" ? "active" : "") + '" data-l="ja" type="button">JA</button>' +
            '<button class="seg-btn ' + (DATA.ui_language === "en" ? "active" : "") + '" data-l="en" type="button">EN</button>' +
          '</div></div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("settings.hotkeys_section")) + '</div>' +
      '<div class="card">' +
        '<div class="grid-2">' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("settings.hotkey_type_focus")) + '</label><input class="field-input" id="hkType" value="' + escapeHtml(hk.type_focus) + '"></div>' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("settings.hotkey_toggle_recap")) + '</label><input class="field-input" id="hkRecap" value="' + escapeHtml(hk.toggle_recap || "") + '" placeholder="' + escapeHtml(t("settings.hotkey_empty_hint")) + '"></div>' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("settings.hotkey_toggle_window")) + '</label><input class="field-input" id="hkWin" value="' + escapeHtml(hk.toggle_window) + '"></div>' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("settings.hotkey_toggle_mic")) + '</label><input class="field-input" id="hkMic" value="' + escapeHtml(hk.toggle_mic) + '" placeholder="' + escapeHtml(t("settings.hotkey_empty_hint")) + '"></div>' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("settings.hotkey_push_to_talk")) + '</label><input class="field-input" id="hkPtt" value="' + escapeHtml(hk.push_to_talk) + '" placeholder="' + escapeHtml(t("settings.hotkey_empty_hint")) + '"></div>' +
        '</div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("settings.hotkey_pin_spotlight")) + '</span><div class="toggle ' + (hk.spotlight_pinned ? 'on' : '') + '" id="tgPin"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("settings.auto_start")) + '</span><div class="toggle ' + (hk.auto_start ? 'on' : '') + '" id="tgAutoStart"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("settings.auto_wake")) + '</span><div class="toggle ' + (hk.auto_wake ? 'on' : '') + '" id="tgAutoWake"></div></div>' +
      '</div>';

    pane.querySelectorAll("#themeModeSeg .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "set_theme_mode", mode: b.dataset.tm }); });
    });
    pane.querySelector("#tgMouseInvisible").addEventListener("click", function () {
      post({ type: "set_glass_appearance", mouse_invisible: !ap.mouse_invisible });
    });
    pane.querySelector("#btnToggleReposition").addEventListener("click", function () {
      post({ type: "set_reposition_mode", active: !ap.reposition_mode });
    });
    pane.querySelector("#sIdleOp").addEventListener("input", function (e) {
      pane.querySelector("#vIdleOp").textContent = e.target.value + "%";
      post({ type: "set_glass_appearance", idle_opacity: Number(e.target.value) / 100 });
    });
    pane.querySelector("#sActiveOp").addEventListener("input", function (e) {
      pane.querySelector("#vActiveOp").textContent = e.target.value + "%";
      post({ type: "set_glass_appearance", active_opacity: Number(e.target.value) / 100 });
    });
    pane.querySelector("#sHerOp").addEventListener("input", function (e) {
      pane.querySelector("#vHerOp").textContent = e.target.value + "%";
      post({ type: "set_glass_appearance", her_text_opacity: Number(e.target.value) / 100 });
    });
    pane.querySelector("#sBlur").addEventListener("input", function (e) {
      pane.querySelector("#vBlur").textContent = e.target.value + "px";
      post({ type: "set_glass_appearance", glass_blur: Number(e.target.value) });
    });
    pane.querySelectorAll("#delaySeg .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "set_glass_appearance", collapse_delay_secs: Number(b.dataset.sec) }); });
    });
    pane.querySelectorAll("#sizeSeg .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "set_glass_appearance", avatar_size: Number(b.dataset.sz) }); });
    });
    pane.querySelector("#tgThought").addEventListener("click", function () { post({ type: "set_subtitles", show_thought: !ap.show_thought }); });
    pane.querySelector("#tgReplySub").addEventListener("click", function () { post({ type: "set_subtitles", reply_subtitles: !ap.reply_subtitles }); });
    pane.querySelector("#tgVoiceSub").addEventListener("click", function () { post({ type: "set_subtitles", voice_subtitles: !ap.voice_subtitles }); });
    pane.querySelectorAll("#uiLangSeg .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "set_ui_language", lang: b.dataset.l }); });
    });

    function pushHotkeys(pinnedOverride) {
      post({
        type: "set_hotkeys",
        type_focus: pane.querySelector("#hkType").value,
        toggle_window: pane.querySelector("#hkWin").value,
        toggle_recap: pane.querySelector("#hkRecap").value,
        toggle_mic: pane.querySelector("#hkMic").value,
        push_to_talk: pane.querySelector("#hkPtt").value,
        spotlight_pinned: typeof pinnedOverride === "boolean" ? pinnedOverride : hk.spotlight_pinned
      });
    }
    ["#hkType", "#hkRecap", "#hkWin", "#hkMic", "#hkPtt"].forEach(function (sel) {
      pane.querySelector(sel).addEventListener("change", function () { pushHotkeys(); });
    });
    pane.querySelector("#tgPin").addEventListener("click", function () { pushHotkeys(!hk.spotlight_pinned); });
    pane.querySelector("#tgAutoStart").addEventListener("click", function () { post({ type: "set_startup", auto_start: !hk.auto_start, auto_wake: hk.auto_wake }); });
    pane.querySelector("#tgAutoWake").addEventListener("click", function () { post({ type: "set_startup", auto_start: hk.auto_start, auto_wake: !hk.auto_wake }); });
  }

  function renderTabAudio(pane) {
    const a = DATA.audio;
    const micOptions = [{ value: "", label: t("settings.follow_system") }].concat(
      a.input_devices.map(function (d) { return { value: d.id, label: d.name }; })
    );
    const outOptions = [{ value: "", label: t("settings.follow_system") }].concat(
      a.output_devices.map(function (d) { return { value: d.id, label: d.name }; })
    );
    const asrLangOptions = [
      { value: "auto", label: t("settings.asr_lang_auto") },
      { value: "zh", label: t("language.zh") },
      { value: "ja", label: t("language.ja") },
      { value: "en", label: t("language.en") }
    ];
    const voiceVersions = (a.voice_versions && Array.isArray(a.voice_versions.versions))
      ? a.voice_versions.versions
      : [];
    pane.innerHTML =
      '<div class="sec-title">' + escapeHtml(t("settings.sound_devices_section")) + '</div>' +
      '<div class="card">' +
        '<div class="grid-2">' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("voice.mic")) + '</label>' +
            renderGlassSelectHtml("selMic", micOptions, a.selected_input || "") + '</div>' +
          '<div class="row-col"><label class="row-label">' + escapeHtml(t("settings.headphones_speakers")) + '</label>' +
            renderGlassSelectHtml("selOut", outOptions, a.selected_output || "") + '</div>' +
        '</div>' +
        '<div class="row-col"><label class="row-label">' + escapeHtml(t("policy_label.asr_language")) + '</label>' +
          renderGlassSelectHtml("selAsrLang", asrLangOptions, a.asr_language || "auto") + '</div>' +
        '<div class="row-col"><div class="row"><span class="row-label">' + escapeHtml(t("settings.speech_volume")) + '</span><span class="slider-val" id="vVol">' + a.volume_percent + '%</span></div>' +
          '<div class="slider-row"><input type="range" id="sVol" min="0" max="100" value="' + a.volume_percent + '"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("settings.bt_keep_connected")) + '</span><div class="toggle ' + (a.bt_keep_alive ? 'on' : '') + '" id="tgBtKeep"></div></div>' +
        (a.bt_hfp_warning ? '<div class="badge warn">' + escapeHtml(t("settings.bt_hfp_warning")) + '</div>' : '') +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.voice_confirm_before_send")) + '</span><div class="toggle ' + (a.voice_confirm ? 'on' : '') + '" id="tgVConf"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.backchannels_enabled")) + '</span><div class="toggle ' + (a.backchannels ? 'on' : '') + '" id="tgBackch"></div></div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("voice_ui.voiceprint_section")) + '</div>' +
      '<div class="card">' +
        '<div class="row">' +
          '<div><div class="row-label">' + escapeHtml(a.voiceprint_count > 0 ? t("voice_ui.voiceprint_count", { count: a.voiceprint_count }) : t("voice_ui.voiceprint_empty")) + '</div>' +
          '<div class="row-desc">' + escapeHtml(t("onboarding.vp_desc")) + '</div></div>' +
          '<div style="display:flex;gap:8px;">' +
            '<button class="btn small soft" id="btnOpenVpWiz" type="button">' + escapeHtml(t("voice_ui.voiceprint_enroll")) + '</button>' +
            (a.voiceprint_count > 0 ? '<button class="btn small" id="btnClearVp" type="button">' + escapeHtml(t("voice_ui.voiceprint_clear")) + '</button>' : '') +
          '</div>' +
        '</div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("voice_ui.section_title")) + '</div>' +
      '<div class="card">' +
        '<div class="row">' +
          '<input class="field-input" id="customPrevLine" style="flex:1;" value="' + escapeHtml(a.preview_text) + '" placeholder="' + escapeHtml(t("voice_ui.preview_hint")) + '">' +
          '<button class="btn small soft" id="btnImpFile" type="button">' + escapeHtml(t("voice_ui.pick_audio")) + '</button>' +
          '<button class="btn small soft" id="btnImpDir" type="button">' + escapeHtml(t("voice_ui.pick_folder")) + '</button>' +
        '</div>' +
        (a.voice_message ? '<div class="row-desc" style="color:var(--accent-warm);">' + escapeHtml(a.voice_message) + '</div>' : '') +
        (a.voice_draft_count > 0
          ? '<div class="row"><span class="badge accent">' + escapeHtml(t("voice_ui.draft_summary", { count: a.voice_draft_count })) + '</span><div style="display:flex;gap:8px;"><button class="btn small primary" id="btnCommitVoice" type="button">' + escapeHtml(t("voice_ui.commit_btn")) + '</button><button class="btn small" id="btnDiscardVoice" type="button">' + escapeHtml(t("voice_ui.discard")) + '</button></div></div>'
          : '') +
        (voiceVersions.length > 0
          ? '<div class="divider"></div>' +
            '<div class="row-label">' + escapeHtml(t("voice_ui.versions_title")) + '</div>' +
            voiceVersions.map(function (ver) {
              return '<div class="row" style="padding:8px 10px;border-radius:10px;background:var(--input-bg);">' +
                '<div style="min-width:0;"><div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">' +
                  '<strong style="font-size:12.5px;">' + escapeHtml(ver.label || ver.version_id) + '</strong>' +
                  (ver.active ? '<span class="badge ok">' + escapeHtml(t("voice_ui.version_active")) + '</span>' : '') +
                '</div>' +
                (ver.created_at ? '<div class="row-desc">' + escapeHtml(ver.created_at) + '</div>' : '') +
                '</div>' +
                (!ver.active
                  ? '<button class="btn small soft" data-vrestore="' + escapeHtml(ver.version_id) + '" type="button">' + escapeHtml(t("voice_ui.version_restore")) + '</button>'
                  : '') +
              '</div>';
            }).join("")
          : '') +
        '<div class="emo-grid">' +
          a.moods.map(function (m) {
            const stLbl = m.status === "ready_cached" ? t("voice_ui.asset_ready_cached")
              : (m.status === "ready" ? t("voice_ui.asset_ready") : (m.status === "registered" ? t("voice_ui.asset_registered") : "-"));
            return '<div class="emo-card ' + (m.playing_synth || m.playing_ref ? 'playing' : '') + '">' +
              '<div class="row" style="gap:6px;"><strong style="font-size:12.5px;">' + escapeHtml(m.label) + '</strong><span style="font-size:10.5px;color:var(--text-muted);">' + escapeHtml(stLbl) + '</span></div>' +
              '<div style="font-size:11px;color:var(--text-muted);line-height:1.45;min-height:28px;">' + escapeHtml(m.sample) + '</div>' +
              '<div style="display:flex;gap:6px;">' +
                '<button class="btn small ' + (m.playing_synth ? 'primary' : 'soft') + '" data-synth="' + escapeHtml(m.key) + '" style="flex:1;justify-content:center;" type="button">' + escapeHtml(m.playing_synth ? t("voice_ui.stop_synth") : t("voice_ui.synth_btn")) + '</button>' +
                (m.has_reference ? '<button class="btn small" data-ref="' + escapeHtml(m.key) + '" type="button">' + escapeHtml(t("voice_ui.orig_btn")) + '</button>' : '') +
              '</div></div>';
          }).join("") +
        '</div>' +
      '</div>';

    mountGlassSelect(pane, "selMic", micOptions, a.selected_input || "", function (val) {
      post({ type: "set_audio_devices", input_device: val });
    });
    mountGlassSelect(pane, "selOut", outOptions, a.selected_output || "", function (val) {
      post({ type: "set_audio_devices", output_device: val });
    });
    mountGlassSelect(pane, "selAsrLang", asrLangOptions, a.asr_language || "auto", function (val) {
      post({ type: "set_audio_devices", asr_language: val });
    });
    pane.querySelector("#sVol").addEventListener("change", function (e) { post({ type: "set_audio_devices", volume_percent: Number(e.target.value) }); });
    pane.querySelector("#sVol").addEventListener("input", function (e) { pane.querySelector("#vVol").textContent = e.target.value + "%"; });
    pane.querySelector("#tgBtKeep").addEventListener("click", function () { post({ type: "set_audio_devices", bt_keep_alive: !a.bt_keep_alive }); });
    pane.querySelector("#tgVConf").addEventListener("click", function () { post({ type: "set_audio_devices", voice_confirm: !a.voice_confirm }); });
    pane.querySelector("#tgBackch").addEventListener("click", function () { post({ type: "set_audio_devices", backchannels: !a.backchannels }); });
    pane.querySelector("#btnOpenVpWiz").addEventListener("click", function () { post({ type: "open_modal", mode: "wizard", step: "voiceprint" }); });
    const clrVp = pane.querySelector("#btnClearVp");
    if (clrVp) clrVp.addEventListener("click", function () { post({ type: "clear_voiceprint" }); });
    pane.querySelector("#customPrevLine").addEventListener("change", function (e) { post({ type: "set_voice_preview_text", text: e.target.value }); });
    pane.querySelector("#btnImpFile").addEventListener("click", function () { post({ type: "import_voice_files", emotion: null }); });
    pane.querySelector("#btnImpDir").addEventListener("click", function () { post({ type: "import_voice_folder" }); });
    const cBtn = pane.querySelector("#btnCommitVoice");
    if (cBtn) cBtn.addEventListener("click", function () { post({ type: "commit_voice_draft" }); });
    const dBtn = pane.querySelector("#btnDiscardVoice");
    if (dBtn) dBtn.addEventListener("click", function () { post({ type: "discard_voice_draft" }); });
    pane.querySelectorAll("[data-vrestore]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "restore_voice_version", version_id: b.dataset.vrestore }); });
    });
    pane.querySelectorAll("[data-synth]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "preview_voice", emotion: b.dataset.synth }); });
    });
    pane.querySelectorAll("[data-ref]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "preview_reference_voice", emotion: b.dataset.ref }); });
    });
  }

  function renderTabPerf(pane) {
    const b = DATA.brain;
    const brainOptions = [{ value: "", label: t("settings.auto_select") }].concat(
      b.brains.map(function (br) { return { value: br.folder, label: br.title }; })
    );
    pane.innerHTML =
      '<div class="sec-title">' + escapeHtml(t("settings.brain_section")) + '</div>' +
      '<div class="card">' +
        '<div class="row">' +
          '<div><div class="row-label">' + escapeHtml(t("settings.brain_section")) + '</div><div class="row-desc">' + escapeHtml(t("settings.local_brain_hint")) + '</div></div>' +
        '</div>' +
        '<div class="divider"></div>' +
        '<div class="row-col"><label class="row-label">' + escapeHtml(t("settings.local_brain_label")) + '</label>' +
          renderGlassSelectHtml("selBrain", brainOptions, b.active_brain || "") + '</div>' +
        '<div class="divider"></div>' +
        '<div class="row"><div><div class="row-label">' + escapeHtml(t("settings.vram_mode")) + '</div><div class="row-desc">' + escapeHtml(t("settings.vram_auto_hint")) + '</div></div>' +
          '<div class="seg-group" id="vramSeg">' +
            '<button class="seg-btn ' + (b.vram_mode === "auto" ? 'active' : '') + '" data-vm="auto" type="button">' + escapeHtml(t("settings.vram_auto")) + '</button>' +
            '<button class="seg-btn ' + (b.vram_mode === "full" ? 'active' : '') + '" data-vm="full" type="button">' + escapeHtml(t("settings.vram_full")) + '</button>' +
            '<button class="seg-btn ' + (b.vram_mode === "low" ? 'active' : '') + '" data-vm="low" type="button">' + escapeHtml(t("settings.vram_low")) + '</button>' +
          '</div></div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("settings.igpu_title")) + '</div>' +
      '<div class="card">' +
        '<div class="row"><div><div class="row-label">' + escapeHtml(t("settings.igpu_title")) + '</div><div class="row-desc">' + escapeHtml(t("settings.igpu_desc")) + '</div></div>' +
          '<div style="display:flex;gap:8px;align-items:center;">' +
            '<button class="btn small" id="btnRefreshIgpu" type="button">' + escapeHtml(t("settings.igpu_refresh")) + '</button>' +
            '<button class="btn small soft" id="btnPickIgpu" type="button">' + escapeHtml(t("settings.igpu_add_btn")) + '</button>' +
          '</div></div>' +
        '<div class="divider"></div>' +
        '<div class="row-desc">' + escapeHtml(t("settings.igpu_live_dgpu_label")) + '</div>' +
        (b.vram_processes && b.vram_processes.length > 0
          ? b.vram_processes.map(function (c) {
              const isAssigned = b.igpu_assigned.some(function (a) {
                return String(a.path || "").toLowerCase() === String(c.path || "").toLowerCase();
              });
              return '<div class="row" style="padding:8px 10px;border-radius:10px;background:var(--input-bg);">' +
                '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-width:0;">' +
                  '<strong style="font-size:12.5px;">' + escapeHtml(c.name) + '</strong>' +
                  '<span class="badge warn">' + escapeHtml(t("settings.igpu_candidate_item", { name: c.name, mib: c.dgpu_mib })) + '</span>' +
                '</div>' +
                '<div style="display:flex;gap:6px;flex-shrink:0;">' +
                  (!isAssigned
                    ? '<button class="btn small soft" data-addigpu="' + escapeHtml(c.path) + '" type="button">' + escapeHtml(t("settings.igpu_add_item", { name: c.name })) + '</button>'
                    : '') +
                  '<button class="btn small" data-killvram="' + escapeHtml(c.path) + '" type="button">' + escapeHtml(t("settings.vram_end_btn")) + '</button>' +
                '</div></div>';
            }).join("")
          : '<div class="row-desc" style="opacity:0.78;">' + escapeHtml(t("settings.igpu_no_dgpu_apps")) + '</div>') +
        (b.igpu_assigned.length > 0 ? '<div class="divider"></div>' : '') +
        b.igpu_assigned.map(function (a) {
          let badgeCls = "";
          let badgeTxt = "";
          if (a.state === "running_igpu") {
            badgeCls = "ok";
            badgeTxt = t("settings.igpu_state_running_igpu");
          } else if (a.state === "running_dgpu") {
            badgeCls = "warn";
            badgeTxt = t("settings.igpu_state_running_dgpu", { mib: a.dgpu_mib });
          } else if (a.state === "pref_missing") {
            badgeCls = "warn";
            badgeTxt = t("settings.igpu_state_pref_missing");
          } else {
            badgeCls = "";
            badgeTxt = t("settings.igpu_state_stopped");
          }
          return '<div class="row" style="padding:8px 10px;border-radius:10px;background:var(--input-bg);">' +
            '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-width:0;"><strong style="font-size:13px;">' + escapeHtml(a.name) + '</strong>' +
            '<span class="badge ' + badgeCls + '">' + escapeHtml(badgeTxt) + '</span></div>' +
            '<div style="display:flex;gap:6px;flex-shrink:0;">' +
              (a.state === "pref_missing"
                ? '<button class="btn small soft" data-reapplyigpu="' + escapeHtml(a.path) + '" type="button">' + escapeHtml(t("settings.igpu_reassign")) + '</button>'
                : '') +
              '<button class="btn small" data-rmigpu="' + escapeHtml(a.path) + '" type="button">' + escapeHtml(t("common.reset")) + '</button>' +
            '</div></div>';
        }).join("") +
      '</div>';

    mountGlassSelect(pane, "selBrain", brainOptions, b.active_brain || "", function (val) {
      post({ type: "set_brain_config", active_brain: val });
    });
    pane.querySelectorAll("#vramSeg .seg-btn").forEach(function (btn) {
      btn.addEventListener("click", function () { post({ type: "set_brain_config", vram_mode: btn.dataset.vm }); });
    });
    pane.querySelector("#btnRefreshIgpu").addEventListener("click", function () { post({ type: "refresh_igpu_processes" }); });
    pane.querySelector("#btnPickIgpu").addEventListener("click", function () { post({ type: "pick_igpu_app" }); });
    pane.querySelectorAll("[data-addigpu]").forEach(function (b2) {
      b2.addEventListener("click", function () { post({ type: "toggle_igpu_app", path: b2.dataset.addigpu, enable: true }); });
    });
    pane.querySelectorAll("[data-killvram]").forEach(function (b2) {
      b2.addEventListener("click", function () { post({ type: "terminate_vram_process", path: b2.dataset.killvram }); });
    });
    pane.querySelectorAll("[data-reapplyigpu]").forEach(function (b2) {
      b2.addEventListener("click", function () { post({ type: "toggle_igpu_app", path: b2.dataset.reapplyigpu, enable: true }); });
    });
    pane.querySelectorAll("[data-rmigpu]").forEach(function (b2) {
      b2.addEventListener("click", function () { post({ type: "toggle_igpu_app", path: b2.dataset.rmigpu, enable: false }); });
    });
  }

  function renderTabPerception(pane) {
    const s = DATA.senses;
    const r = DATA.rhythm || { away_minutes: 30, nudge_level: "normal", dnd_enabled: false, dnd_start: 23, dnd_end: 7 };
    const m = DATA.mobile;
    const st = m.status || {};
    const pairActive = m.pair && m.pair_remaining_secs > 0;
    const mm = String(Math.floor((m.pair_remaining_secs || 0) / 60)).padStart(2, "0");
    const ss = String((m.pair_remaining_secs || 0) % 60).padStart(2, "0");
    const pairedDevices = Array.isArray(st.devices) ? st.devices : [];
    const connectedPhones = Array.isArray(st.phones) ? st.phones : [];

    const senseItems = [
      ["sees_screen", "settings.sense_screen"],
      ["screen_text_enabled", "policy_sw.screen_text_enabled"],
      ["microphone_enabled", "settings.sense_mic"],
      ["system_audio_enabled", "settings.sense_system_audio"],
      ["system_audio_focus_only", "policy_sw.system_audio_focus_only"],
      ["voiceprint_check", "settings.sense_voiceprint"],
      ["camera", "settings.sense_camera"],
      ["heart_rate", "settings.sense_heart_rate"],
      ["health_sleep", "settings.sense_health_sleep"],
      ["motion_activity", "settings.sense_motion"],
      ["device_state", "settings.sense_device_state"],
      ["location_enabled", "settings.sense_location"]
    ];
    const nudgeOptions = [
      { value: "quiet", label: t("settings.nudge_quiet") },
      { value: "normal", label: t("settings.nudge_normal") },
      { value: "frequent", label: t("settings.nudge_frequent") }
    ];
    const hourOptions = [];
    for (let h = 0; h < 24; h++) {
      const hh = String(h).padStart(2, "0") + ":00";
      hourOptions.push({ value: String(h), label: hh });
    }

    pane.innerHTML =
      '<div class="sec-title">' + escapeHtml(t("settings.phone_senses_section")) + '</div>' +
      '<div class="card"><div class="grid-2">' +
        senseItems.map(function (it) {
          return '<div class="row"><span style="font-size:12.5px;">' + escapeHtml(t(it[1])) + '</span><div class="toggle ' + (s[it[0]] ? 'on' : '') + '" data-sense="' + it[0] + '"></div></div>';
        }).join("") +
      '</div></div>' +

      '<div class="sec-title">' + escapeHtml(t("settings.rhythm_section")) + '</div>' +
      '<div class="card">' +
        '<div class="row-col"><label class="row-label">' + escapeHtml(t("policy_label.nudge_level")) + '</label>' +
          renderGlassSelectHtml("selNudgeLevel", nudgeOptions, r.nudge_level || "normal") + '</div>' +
        '<div class="divider"></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("settings.dnd_enable")) + '</span><div class="toggle ' + (r.dnd_enabled ? 'on' : '') + '" id="tgDnd"></div></div>' +
        '<div class="grid-2" style="' + (r.dnd_enabled ? '' : 'opacity:0.55;') + '">' +
          '<div class="row-col"><label class="row-desc">' + escapeHtml(t("settings.dnd_from")) + '</label>' +
            renderGlassSelectHtml("selDndStart", hourOptions, String(r.dnd_start != null ? r.dnd_start : 23)) + '</div>' +
          '<div class="row-col"><label class="row-desc">' + escapeHtml(t("settings.dnd_to")) + '</label>' +
            renderGlassSelectHtml("selDndEnd", hourOptions, String(r.dnd_end != null ? r.dnd_end : 7)) + '</div>' +
        '</div>' +
        '<div class="divider"></div>' +
        '<div class="row-col"><div class="row"><span class="row-label">' + escapeHtml(t("settings.away_minutes")) + '</span><span class="slider-val" id="vAwayMin">' + escapeHtml(t("settings.away_minutes_val", { mins: r.away_minutes || 30 })) + '</span></div>' +
          '<div class="slider-row"><input type="range" id="sAwayMin" min="5" max="180" step="5" value="' + (r.away_minutes || 30) + '"></div></div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("mobile.section")) + '</div>' +
      '<div class="card">' +
        '<div class="row"><div><div class="row-label">' + escapeHtml(t("mobile.enable")) + '</div>' +
          '<div class="row-desc">' + escapeHtml(m.enabled ? (connectedPhones.length > 0 ? connectedPhones.map(function (p) { return p.name + " - " + p.doing; }).join(", ") : t("mobile.none_connected")) : t("mobile.disabled_hint")) + '</div></div>' +
          '<div class="toggle ' + (m.enabled ? 'on' : '') + '" id="tgMobEn"></div></div>' +
        (m.error ? '<div class="badge warn">' + escapeHtml(m.error) + '</div>' : '') +
        (m.note ? '<div class="badge accent">' + escapeHtml(m.note) + '</div>' : '') +
        (m.enabled
          ? '<div class="divider"></div>' +
            '<div class="row"><div><div class="row-label">' + escapeHtml(t("mobile.pair_new")) + '</div><div class="row-desc">' + escapeHtml(t("mobile.pair_hint")) + '</div></div>' +
              '<div style="display:flex;gap:8px;">' +
                '<button class="btn small" id="btnMobRefresh" type="button">' + escapeHtml(t("mobile.refresh_status")) + '</button>' +
                (pairActive
                  ? '<button class="btn small" id="btnMobPairCancel" type="button">' + escapeHtml(t("common.cancel")) + '</button>'
                  : '<button class="btn small primary" id="btnMobPairBegin" type="button">' + escapeHtml(t("mobile.show_pair_qr")) + '</button>') +
              '</div></div>' +
            (pairActive
              ? '<div class="row" style="padding:12px;border-radius:14px;background:var(--input-bg);justify-content:flex-start;">' +
                buildQrMatrixSvg(m.pair.qr_matrix) +
                '<div class="row-col"><strong>' + escapeHtml(t("mobile.pair_countdown", { mmss: mm + ":" + ss })) + '</strong>' +
                '<button class="btn small soft" id="btnCopyPairUri" type="button">' + escapeHtml(t("mobile.copy_pair_code")) + '</button></div></div>'
              : '') +
            '<div class="divider"></div>' +
            '<div class="row-label">' + escapeHtml(t("mobile.paired_list")) + '</div>' +
            (pairedDevices.length === 0
              ? '<div class="row-desc">' + escapeHtml(t("mobile.no_paired")) + '</div>'
              : pairedDevices.map(function (d) {
                  return '<div class="row" style="padding:8px 10px;border-radius:10px;background:var(--input-bg);">' +
                    '<strong style="font-size:13px;">' + escapeHtml(d.name) + '</strong>' +
                    '<div style="display:flex;gap:6px;">' +
                      '<button class="btn small soft" data-mcopy="' + escapeHtml(d.dev) + '" type="button">' + escapeHtml(t("mobile.copy_addr_code")) + '</button>' +
                      '<button class="btn small" data-mforget="' + escapeHtml(d.dev) + '" type="button">' + escapeHtml(t("mobile.forget")) + '</button>' +
                    '</div></div>';
                }).join("")) +
            '<div class="divider"></div>' +
            '<div class="row-col"><div class="row-label">' + escapeHtml(t("mobile.away_title")) + '</div><div class="row-desc">' + escapeHtml(t("mobile.away_hint")) + '</div>' +
              '<div class="grid-2">' +
                '<input class="field-input" id="edMailUser" value="' + escapeHtml(m.mail_user || "") + '" placeholder="' + escapeHtml(t("mobile.mail_addr_hint")) + '">' +
                '<input class="field-input" id="edMailPass" type="password" placeholder="' + escapeHtml(t("mobile.mail_pass_hint")) + '">' +
              '</div>' +
              '<div style="display:flex;gap:8px;">' +
                '<button class="btn small primary" id="btnSaveMail" type="button">' + escapeHtml(t("mobile.save_and_sync")) + '</button>' +
                '<button class="btn small" id="btnClearMail" type="button">' + escapeHtml(t("mobile.clear_config")) + '</button>' +
              '</div></div>'
          : '') +
      '</div>';

    pane.querySelectorAll("[data-sense]").forEach(function (tg) {
      tg.addEventListener("click", function () {
        const k = tg.dataset.sense;
        post({ type: "set_sense_toggle", key: k, value: !s[k] });
      });
    });
    mountGlassSelect(pane, "selNudgeLevel", nudgeOptions, r.nudge_level || "normal", function (val) {
      post({ type: "set_rhythm_settings", nudge_level: val });
    });
    mountGlassSelect(pane, "selDndStart", hourOptions, String(r.dnd_start != null ? r.dnd_start : 23), function (val) {
      post({ type: "set_rhythm_settings", dnd_range: [Number(val), Number(r.dnd_end != null ? r.dnd_end : 7)] });
    });
    mountGlassSelect(pane, "selDndEnd", hourOptions, String(r.dnd_end != null ? r.dnd_end : 7), function (val) {
      post({ type: "set_rhythm_settings", dnd_range: [Number(r.dnd_start != null ? r.dnd_start : 23), Number(val)] });
    });
    pane.querySelector("#tgDnd").addEventListener("click", function () {
      if (r.dnd_enabled) {
        post({ type: "set_rhythm_settings", dnd_range: null });
      } else {
        post({ type: "set_rhythm_settings", dnd_range: [Number(r.dnd_start != null ? r.dnd_start : 23), Number(r.dnd_end != null ? r.dnd_end : 7)] });
      }
    });
    pane.querySelector("#sAwayMin").addEventListener("input", function (e) {
      pane.querySelector("#vAwayMin").textContent = t("settings.away_minutes_val", { mins: Number(e.target.value) });
    });
    pane.querySelector("#sAwayMin").addEventListener("change", function (e) {
      post({ type: "set_rhythm_settings", away_minutes: Number(e.target.value) });
    });
    pane.querySelector("#tgMobEn").addEventListener("click", function () {
      post({ type: "mobile_cmd", action: "set_enabled", payload: { enabled: !m.enabled } });
    });
    const bRef = pane.querySelector("#btnMobRefresh");
    if (bRef) bRef.addEventListener("click", function () { post({ type: "mobile_cmd", action: "status" }); });
    const bBegin = pane.querySelector("#btnMobPairBegin");
    if (bBegin) bBegin.addEventListener("click", function () { post({ type: "mobile_cmd", action: "pair_begin" }); });
    const bCanc = pane.querySelector("#btnMobPairCancel");
    if (bCanc) bCanc.addEventListener("click", function () { post({ type: "mobile_cmd", action: "pair_cancel" }); });
    const bCopyP = pane.querySelector("#btnCopyPairUri");
    if (bCopyP) bCopyP.addEventListener("click", function () { post({ type: "copy_text", text: m.pair.uri || "" }); });
    pane.querySelectorAll("[data-mcopy]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "mobile_cmd", action: "copy_uri", payload: { dev: b.dataset.mcopy } }); });
    });
    pane.querySelectorAll("[data-mforget]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "mobile_cmd", action: "forget", payload: { dev: b.dataset.mforget } }); });
    });
    const bMail = pane.querySelector("#btnSaveMail");
    if (bMail) bMail.addEventListener("click", function () {
      post({
        type: "mobile_cmd",
        action: "save_mail",
        payload: {
          user: pane.querySelector("#edMailUser").value,
          password: pane.querySelector("#edMailPass").value
        }
      });
    });
    const bClr = pane.querySelector("#btnClearMail");
    if (bClr) bClr.addEventListener("click", function () { post({ type: "mobile_cmd", action: "clear_mail" }); });
  }

  function renderTabSpace(pane) {
    const sp = DATA.space;
    pane.innerHTML =
      '<div class="sec-title">' + escapeHtml(t("settings.sandbox_section")) + '</div>' +
      '<div class="card">' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.her_life_enabled")) + '</span><div class="toggle ' + (sp.her_life_enabled ? 'on' : '') + '" data-sp="her_life_enabled"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.her_pc_enabled")) + '</span><div style="display:flex;gap:8px;align-items:center;"><button class="btn small soft" id="btnViewHerPc" type="button">' + escapeHtml(t("main.view_her_pc")) + '</button><div class="toggle ' + (sp.her_pc_enabled ? 'on' : '') + '" data-sp="her_pc_enabled"></div></div></div>' +
        '<div class="divider"></div>' +
        (sp.sandbox_available
          ? '<div class="row"><div><div class="row-label">' + escapeHtml(t("settings.sandbox_enable")) + '</div><div class="row-desc">' + escapeHtml(t("settings.sandbox_desc")) + '</div></div><div class="toggle ' + (sp.her_sandbox_enabled ? 'on' : '') + '" id="tgSandbox"></div></div>'
          : '<div class="row"><div><div class="row-label">' + escapeHtml(t("settings.sandbox_missing")) + '</div><div class="row-desc">' + escapeHtml(t("settings.sandbox_missing_desc")) + '</div></div><button class="btn small primary" id="btnEnableSandbox" type="button">' + escapeHtml(t("settings.sandbox_enable_btn")) + '</button></div>') +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.her_sandbox_install_allowed")) + '</span><div class="toggle ' + (sp.her_sandbox_install_allowed ? 'on' : '') + '" data-sp="her_sandbox_install_allowed"></div></div>' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.his_pc_control_allowed")) + '</span><div class="toggle ' + (sp.his_pc_control_allowed ? 'on' : '') + '" data-sp="his_pc_control_allowed"></div></div>' +
      '</div>' +

      '<div class="sec-title">' + escapeHtml(t("settings.addons_section")) + '</div>' +
      '<div class="card">' +
        '<div class="row"><span class="row-label">' + escapeHtml(t("policy_sw.addons_acting_allowed")) + '</span><div class="toggle ' + (sp.addons_acting_allowed ? 'on' : '') + '" data-sp="addons_acting_allowed"></div></div>' +
        (sp.addons.length === 0
          ? '<div class="row-desc">' + escapeHtml(t("settings.addons_empty")) + '</div>'
          : sp.addons.map(function (ad) {
              return '<div class="row" style="padding:10px 12px;border-radius:12px;background:var(--input-bg);">' +
                '<strong style="font-size:13px;">' + escapeHtml(ad.name) + '</strong>' +
                '<div style="display:flex;gap:8px;align-items:center;">' +
                  (ad.has_settings ? '<button class="btn small" data-adset="' + escapeHtml(ad.id) + '" type="button">' + escapeHtml(t("settings.addon_open_settings")) + '</button>' : '') +
                  '<div class="toggle ' + (ad.enabled ? 'on' : '') + '" data-adtg="' + escapeHtml(ad.id) + '" data-aden="' + (ad.enabled ? "1" : "0") + '"></div>' +
                '</div></div>';
            }).join("")) +
      '</div>';

    pane.querySelector("#btnViewHerPc").addEventListener("click", function () { post({ type: "open_modal", mode: "her_pc" }); });
    pane.querySelectorAll("[data-sp]").forEach(function (tg) {
      tg.addEventListener("click", function () {
        const k = tg.dataset.sp;
        post({ type: "set_sense_toggle", key: k, value: !sp[k] });
      });
    });
    const tgSb = pane.querySelector("#tgSandbox");
    if (tgSb) tgSb.addEventListener("click", function () { post({ type: "toggle_sandbox", enabled: !sp.her_sandbox_enabled }); });
    const btnSb = pane.querySelector("#btnEnableSandbox");
    if (btnSb) btnSb.addEventListener("click", function () { post({ type: "enable_sandbox_elevated" }); });
    pane.querySelectorAll("[data-adtg]").forEach(function (tg) {
      tg.addEventListener("click", function () { post({ type: "toggle_addon", addon_id: tg.dataset.adtg, enabled: tg.dataset.aden !== "1" }); });
    });
    pane.querySelectorAll("[data-adset]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "open_addon_settings", addon_id: b.dataset.adset }); });
    });
  }

  function renderTabResources(pane) {
    const models = DATA.models;
    pane.innerHTML =
      '<div class="sec-title">' + escapeHtml(t("onboarding.models_section_title")) + '</div>' +
      '<div class="card">' +
        '<div class="row">' +
          '<div><div class="row-label">' + escapeHtml(t("modal.portable_title")) + '</div><div class="row-desc">' + escapeHtml(t("modal.portable_desc")) + '</div></div>' +
          '<span class="badge ok">' + escapeHtml(t("modal.portable_badge")) + '</span>' +
        '</div>' +
        '<div class="row">' +
          '<span class="badge ' + (models.has_missing ? 'accent' : 'ok') + '">' + escapeHtml(t("onboarding.models_summary", { ready: models.ready_count, total: models.total })) + '</span>' +
          '<div style="display:flex;gap:8px;flex-wrap:wrap;">' +
            (models.has_missing ? '<button class="btn small primary" id="btnDlAll" type="button">' + escapeHtml(t("onboarding.models_download_all")) + '</button>' : '') +
            '<button class="btn small soft" id="btnReopenBoot" type="button">' + escapeHtml(t("modal.reopen_boot")) + '</button>' +
            '<button class="btn small soft" id="btnReopenGuide" type="button">' + escapeHtml(t("modal.reopen_guide")) + '</button>' +
          '</div>' +
        '</div>' +
        renderHardwareRecHtml(models) +
      '</div>' +
      '<div class="card" style="gap:8px;">' + renderModelSlotsHtml(models) + '</div>';

    const dlAll = pane.querySelector("#btnDlAll");
    if (dlAll) dlAll.addEventListener("click", function () { post({ type: "model_download_all" }); });
    pane.querySelector("#btnReopenBoot").addEventListener("click", function () {
      resetDraftState();
      post({ type: "open_modal", mode: "wizard", step: "models" });
    });
    pane.querySelector("#btnReopenGuide").addEventListener("click", function () { post({ type: "open_modal", mode: "wizard", step: "walkthrough" }); });
    bindModelSlotButtons(pane);
  }

  /* 5-Step First-Launch Initialization & Blank-Canvas Creation Wizard */
  const WIZ_STEPS = [
    { id: "models", num: 1, key: "onboarding.step_models" },
    { id: "create", num: 2, key: "onboarding.step_create" },
    { id: "her_voice", num: 3, key: "onboarding.step_her_voice" },
    { id: "voiceprint", num: 4, key: "onboarding.step_voiceprint" },
    { id: "walkthrough", num: 5, key: "onboarding.step_walkthrough" }
  ];

  function renderWizard() {
    document.getElementById("modalTitle").textContent = t("onboarding.title");
    document.getElementById("modalSub").textContent = t("onboarding.subtitle");
    document.getElementById("btnRedetect").style.display = "none";

    const curId = (DATA.wizard && DATA.wizard.step) || "models";
    const curIdx = WIZ_STEPS.findIndex(function (s) { return s.id === curId; });

    const stepsEl = document.getElementById("wizardSteps");
    stepsEl.innerHTML = WIZ_STEPS.map(function (s, idx) {
      const cls = s.id === curId ? "active" : (idx < curIdx ? "done" : "");
      return '<button class="w-step-pill ' + cls + '" data-wstep="' + s.id + '" type="button"><span class="w-step-num">' + s.num + '</span><span>' + escapeHtml(t(s.key)) + '</span></button>';
    }).join("");
    stepsEl.querySelectorAll("[data-wstep]").forEach(function (b) {
      b.addEventListener("click", function () { post({ type: "set_wizard_step", step: b.dataset.wstep }); });
    });

    const body = document.getElementById("wizardBody");
    const scrollTop = body.scrollTop;
    if (curId === "models") renderWizModels(body);
    else if (curId === "create") renderWizCreate(body);
    else if (curId === "her_voice") renderWizHerVoice(body);
    else if (curId === "voiceprint") renderWizVoiceprint(body);
    else renderWizWalkthrough(body);
    body.scrollTop = scrollTop;

    const prevBtn = document.getElementById("btnWizPrev");
    const skipBtn = document.getElementById("btnWizSkip");
    const nextBtn = document.getElementById("btnWizNext");
    prevBtn.style.visibility = curIdx === 0 ? "hidden" : "visible";
    prevBtn.textContent = t("onboarding.prev_btn");
    skipBtn.textContent = t("onboarding.skip_for_now");
    nextBtn.textContent = curIdx === WIZ_STEPS.length - 1 ? t("onboarding.finish_btn") : t("onboarding.next_btn");
  }

  function renderWizModels(body) {
    const models = DATA.models;
    body.innerHTML =
      '<div style="display:flex;flex-direction:column;gap:12px;">' +
        '<div class="card">' +
          '<div class="row">' +
            '<div><div class="row-label">' + escapeHtml(t("onboarding.models_title")) + '</div><div class="row-desc">' + escapeHtml(t("onboarding.models_desc")) + '</div></div>' +
            '<div style="display:flex;gap:8px;align-items:center;">' +
              '<span class="badge ' + (models.has_missing ? 'accent' : 'ok') + '">' + escapeHtml(t("onboarding.models_summary", { ready: models.ready_count, total: models.total })) + '</span>' +
              (models.has_missing ? '<button class="btn small primary" id="wDlAll" type="button">' + escapeHtml(t("onboarding.models_download_all")) + '</button>' : '') +
            '</div>' +
          '</div>' +
          renderHardwareRecHtml(models) +
        '</div>' +
        '<div style="display:flex;flex-direction:column;gap:8px;">' + renderModelSlotsHtml(models) + '</div>' +
      '</div>';
    const bAll = body.querySelector("#wDlAll");
    if (bAll) bAll.addEventListener("click", function () { post({ type: "model_download_all" }); });
    bindModelSlotButtons(body);
  }

  function renderWizCreate(body) {
    const wizDraft = DATA && DATA.wizard && DATA.wizard.draft;
    const isCreated = Boolean(wizDraft && wizDraft.created);
    const activeCharId = String((DATA && DATA.character && DATA.character.id) || "");
    if (!isCreated && syncedWizardCharId !== "") {
      resetDraftState();
    } else if (isCreated && activeCharId !== syncedWizardCharId) {
      draftState.name = String(wizDraft.name || "");
      draftState.address = String(wizDraft.address || "");
      draftState.personality = String(wizDraft.personality || "");
      draftState.scenario = String(wizDraft.scenario || "");
      draftState.avatar_data_url = null;
      syncedWizardCharId = activeCharId;
    }
    const avUrl = draftState.avatar_data_url || (wizDraft && wizDraft.avatar_url) || (isCreated && DATA.character && DATA.character.avatar_url) || null;
    body.innerHTML =
      '<div class="wiz-char-grid">' +
        '<div style="display:flex;flex-direction:column;gap:12px;">' +
          '<div class="card">' +
            '<div class="row">' +
              '<div><div class="row-label">' + escapeHtml(t("onboarding.create_title")) + '</div><div class="row-desc">' + escapeHtml(t("onboarding.create_desc")) + '</div></div>' +
              '<button class="btn small" id="wImportProf" type="button">' + escapeHtml(t("profile.import_json")) + '</button>' +
            '</div>' +
            '<div class="row" style="justify-content:flex-start;gap:16px;">' +
              '<div class="portrait-upload-frame ' + (avUrl ? 'has-photo' : '') + '" id="wPickFrame">' + renderAvatarHtml(avUrl, 76) + '</div>' +
              '<div class="row-col" style="flex:1;">' +
                '<div class="row-desc">' + escapeHtml(t("onboarding.create_photo_hint")) + '</div>' +
                '<div style="display:flex;gap:8px;">' +
                  '<button class="btn small primary" id="wPickPhoto" type="button">' + escapeHtml(avUrl ? t("onboarding.create_photo_change") : t("onboarding.create_photo_btn")) + '</button>' +
                '</div>' +
              '</div>' +
            '</div>' +
          '</div>' +
          '<div class="card">' +
            '<div class="grid-2">' +
              '<div class="row-col"><label class="row-desc">' + escapeHtml(t("character.name")) + '</label><input class="field-input" id="wName" value="' + escapeHtml(draftState.name) + '" placeholder="' + escapeHtml(t("onboarding.create_name_placeholder")) + '"></div>' +
              '<div class="row-col"><label class="row-desc">' + escapeHtml(t("profile.address_label")) + '</label><input class="field-input" id="wAddr" value="' + escapeHtml(draftState.address) + '" placeholder="' + escapeHtml(t("onboarding.create_addr_placeholder")) + '"></div>' +
            '</div>' +
            '<div class="row-col"><label class="row-desc">' + escapeHtml(t("profile.section_persona")) + '</label><textarea class="field-textarea" id="wPers" placeholder="' + escapeHtml(t("onboarding.create_persona_placeholder")) + '">' + escapeHtml(draftState.personality) + '</textarea></div>' +
            '<div class="row-col"><label class="row-desc">' + escapeHtml(t("profile.scenario_label")) + '</label><textarea class="field-textarea" id="wScen" placeholder="' + escapeHtml(t("onboarding.create_scenario_placeholder")) + '">' + escapeHtml(draftState.scenario) + '</textarea></div>' +
          '</div>' +
        '</div>' +

        '<div class="card" style="position:sticky;top:0;align-items:center;text-align:center;padding:22px 18px;">' +
          '<div class="portrait-preview-frame ' + (avUrl ? 'has-photo' : '') + '">' + renderAvatarHtml(avUrl, 64) + '</div>' +
          '<div id="wPrevName" style="font-size:18px;font-weight:600;margin-top:4px;">' + escapeHtml(draftState.name.trim() || t("onboarding.create_blank_notice")) + '</div>' +
          '<p id="wPrevDesc" class="row-desc" style="margin-top:6px;">' + escapeHtml(draftState.personality.trim() || t("modal.empty_canvas_desc")) + '</p>' +
        '</div>' +
      '</div>';

    body.querySelector("#wPickFrame").addEventListener("click", function () { triggerAvatarPicker("wizard"); });
    body.querySelector("#wPickPhoto").addEventListener("click", function () { triggerAvatarPicker("wizard"); });
    body.querySelector("#wImportProf").addEventListener("click", function () {
      profileImportTarget = "wizard";
      document.getElementById("profileImportInput").click();
    });
    body.querySelector("#wName").addEventListener("input", function (e) {
      draftState.name = e.target.value;
      body.querySelector("#wPrevName").textContent = draftState.name.trim() || t("onboarding.create_blank_notice");
    });
    body.querySelector("#wAddr").addEventListener("input", function (e) {
      draftState.address = e.target.value;
    });
    body.querySelector("#wPers").addEventListener("input", function (e) {
      draftState.personality = e.target.value;
      body.querySelector("#wPrevDesc").textContent = draftState.personality.trim() || t("modal.empty_canvas_desc");
    });
    body.querySelector("#wScen").addEventListener("input", function (e) {
      draftState.scenario = e.target.value;
    });
  }

  function renderWizHerVoice(body) {
    const a = DATA.audio || {};
    const moods = Array.isArray(a.moods) ? a.moods : [];
    const readyMoods = moods.filter(function (m) {
      return m.status === "ready_cached" || m.status === "ready" || m.status === "registered";
    });
    const busy = Boolean(a.voice_busy);
    const hasProgress = busy && typeof a.voice_progress === "number";
    const pct = hasProgress ? Math.round(Math.max(0, Math.min(1, a.voice_progress)) * 100) : 0;

    body.innerHTML =
      '<div style="display:flex;flex-direction:column;gap:12px;">' +
        '<div class="card">' +
          '<div class="row">' +
            '<div><div class="row-label">' + escapeHtml(t("onboarding.her_voice_title")) + '</div><div class="row-desc">' + escapeHtml(t("onboarding.her_voice_desc")) + '</div></div>' +
            '<div style="display:flex;gap:8px;flex-wrap:wrap;flex-shrink:0;">' +
              '<button class="btn small primary" id="wImpVoiceFile" type="button"' + (busy ? ' disabled' : '') + '>' + escapeHtml(t("voice_ui.pick_audio")) + '</button>' +
              '<button class="btn small soft" id="wImpVoiceDir" type="button"' + (busy ? ' disabled' : '') + '>' + escapeHtml(t("voice_ui.pick_folder")) + '</button>' +
            '</div>' +
          '</div>' +
          (hasProgress
            ? '<div class="progress-track"><div class="progress-fill" style="width:' + pct + '%;"></div></div>'
            : '') +
          (a.voice_message
            ? '<div class="row-desc" style="color:var(--accent-warm);">' + escapeHtml(a.voice_message) + '</div>'
            : '') +
          (a.voice_draft_count > 0
            ? '<div class="divider"></div>' +
              '<div class="row">' +
                '<span class="badge accent">' + escapeHtml(t("voice_ui.draft_summary", { count: a.voice_draft_count })) + '</span>' +
                '<div style="display:flex;gap:8px;">' +
                  '<button class="btn small primary" id="wCommitVoice" type="button"' + (busy ? ' disabled' : '') + '>' + escapeHtml(t("voice_ui.commit_btn")) + '</button>' +
                  '<button class="btn small" id="wDiscardVoice" type="button"' + (busy ? ' disabled' : '') + '>' + escapeHtml(t("voice_ui.discard")) + '</button>' +
                '</div>' +
              '</div>'
            : '') +
        '</div>' +

        '<div class="card">' +
          '<div class="row">' +
            '<div class="row-label">' + escapeHtml(t("voice_ui.section_title")) + '</div>' +
            '<span class="badge ' + (readyMoods.length > 0 ? 'ok' : '') + '">' +
              escapeHtml(t("onboarding.her_voice_ready_summary", { ready: readyMoods.length, total: moods.length })) +
            '</span>' +
          '</div>' +
          (readyMoods.length === 0
            ? '<div class="row-desc">' + escapeHtml(t("onboarding.her_voice_empty_hint")) + '</div>'
            : '') +
          '<div class="chip-wrap">' +
            moods.map(function (m) {
              const isReady = m.status === "ready_cached" || m.status === "ready" || m.status === "registered";
              return '<span class="badge ' + (isReady ? 'ok' : '') + '">' + escapeHtml(m.label) + '</span>';
            }).join("") +
          '</div>' +
        '</div>' +
      '</div>';

    const bFile = body.querySelector("#wImpVoiceFile");
    if (bFile) bFile.addEventListener("click", function () { post({ type: "import_voice_files", emotion: null }); });
    const bDir = body.querySelector("#wImpVoiceDir");
    if (bDir) bDir.addEventListener("click", function () { post({ type: "import_voice_folder" }); });
    const bCommit = body.querySelector("#wCommitVoice");
    if (bCommit) bCommit.addEventListener("click", function () { post({ type: "commit_voice_draft" }); });
    const bDiscard = body.querySelector("#wDiscardVoice");
    if (bDiscard) bDiscard.addEventListener("click", function () { post({ type: "discard_voice_draft" }); });
  }

  function renderWizVoiceprint(body) {
    const vp = DATA.wizard.voiceprint;
    const cur = vp.prompts[vp.current_index] || vp.prompts[0];
    const isRec = cur.state === "recording";
    const isDone = cur.state === "recorded";
    const recBtnText = isRec ? t("onboarding.vp_recording_btn") : (isDone ? t("onboarding.vp_rerecord_btn") : t("onboarding.vp_record_btn"));
    const pct = Math.round((vp.recorded_count / Math.max(1, vp.total)) * 100);

    body.innerHTML =
      '<div class="vp-stage">' +
        '<div class="vp-ring-outer ' + (isRec ? 'recording' : '') + '">' +
          '<div class="vp-ring-wave"></div>' +
          '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="var(--accent-warm)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
            '<path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path>' +
            '<path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>' +
            '<line x1="12" y1="19" x2="12" y2="23"></line>' +
            '<line x1="8" y1="23" x2="16" y2="23"></line>' +
          '</svg>' +
        '</div>' +
        '<div><strong style="font-size:16px;">' + escapeHtml(t("onboarding.vp_progress", { current: vp.current_index + 1, done: vp.recorded_count, total: vp.total })) + '</strong>' +
          '<p class="row-desc" style="margin-top:4px;">' + escapeHtml(t("onboarding.vp_desc")) + '</p></div>' +
        '<div style="width:min(460px,100%);"><div class="progress-track"><div class="progress-fill" style="width:' + pct + '%;"></div></div></div>' +
        '<span class="badge accent">' + escapeHtml(cur.hint) + '</span>' +
        '<div class="vp-phrase-box">' + escapeHtml(cur.prompt) + '</div>' +
        '<div style="display:flex;gap:10px;flex-wrap:wrap;justify-content:center;">' +
          '<button class="btn primary" id="btnVpRecord" type="button">' + escapeHtml(recBtnText) + '</button>' +
          '<button class="btn soft" id="btnVpSkip" type="button">' + escapeHtml(t("onboarding.vp_skip_btn")) + '</button>' +
        '</div>' +
        '<div class="vp-slot-pills">' +
          vp.prompts.map(function (p, i) {
            const cls = i === vp.current_index ? "current" : (p.state === "recorded" ? "recorded" : "");
            return '<button class="vp-pill ' + cls + '" data-vpidx="' + i + '" type="button">' + (i + 1) + '</button>';
          }).join("") +
        '</div>' +
        (vp.recorded_count > 0 ? '<span class="badge ok">' + escapeHtml(t("onboarding.vp_complete_summary", { done: vp.recorded_count })) + '</span>' : '') +
      '</div>';

    body.querySelector("#btnVpRecord").addEventListener("click", function () {
      post({ type: "enroll_voiceprint_slot", slot_index: vp.current_index });
    });
    body.querySelector("#btnVpSkip").addEventListener("click", function () {
      post({ type: "skip_voiceprint_slot" });
    });
    body.querySelectorAll("[data-vpidx]").forEach(function (b) {
      b.addEventListener("click", function () {
        post({ type: "set_voiceprint_slot", slot_index: Number(b.dataset.vpidx) });
      });
    });
  }

  function renderWizWalkthrough(body) {
    const avHtml = renderAvatarHtml(DATA.character.avatar_url, 36);
    body.innerHTML =
      '<div class="walk-grid">' +
        '<div class="walk-card"><div class="walk-visual"><div style="display:flex;align-items:center;gap:10px;padding:8px 16px 8px 10px;border-radius:99px;background:radial-gradient(circle closest-side at 26% 50%, rgba(247,182,162,0.52), rgba(235,137,173,0.40) 52%, rgba(174,127,224,0.24) 84%, transparent 100%);"><div style="width:36px;height:36px;overflow:hidden;background:transparent;-webkit-mask-image:radial-gradient(circle closest-side at 50% 50%, rgba(0,0,0,1) 0%, rgba(0,0,0,0.94) 34%, rgba(0,0,0,0.52) 58%, rgba(0,0,0,0.14) 78%, rgba(0,0,0,0) 94%);mask-image:radial-gradient(circle closest-side at 50% 50%, rgba(0,0,0,1) 0%, rgba(0,0,0,0.94) 34%, rgba(0,0,0,0.52) 58%, rgba(0,0,0,0.14) 78%, rgba(0,0,0,0) 94%);-webkit-mask-size:100% 100%;mask-size:100% 100%;-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;">' + avHtml + '</div><span style="font-size:12.5px;color:var(--text-her);text-shadow:var(--text-her-halo);">' + escapeHtml(t("spotlight.quiet_with_you")) + '</span></div></div>' +
          '<strong>' + escapeHtml(t("onboarding.walk_card1_title")) + '</strong><p class="row-desc">' + escapeHtml(t("onboarding.walk_card1_desc")) + '</p></div>' +
        '<div class="walk-card"><div class="walk-visual"><span class="badge accent" style="font-size:13px;padding:5px 12px;">Alt + Space</span></div>' +
          '<strong>' + escapeHtml(t("onboarding.walk_card2_title")) + '</strong><p class="row-desc">' + escapeHtml(t("onboarding.walk_card2_desc")) + '</p></div>' +
        '<div class="walk-card"><div class="walk-visual"><span class="badge accent">' + escapeHtml(t("settings.glass_her_clarity")) + ' 100%</span></div>' +
          '<strong>' + escapeHtml(t("onboarding.walk_card3_title")) + '</strong><p class="row-desc">' + escapeHtml(t("onboarding.walk_card3_desc")) + '</p></div>' +
        '<div class="walk-card"><div class="walk-visual"><span class="badge">' + escapeHtml(t("settings.title")) + '</span></div>' +
          '<strong>' + escapeHtml(t("onboarding.walk_card4_title")) + '</strong><p class="row-desc">' + escapeHtml(t("onboarding.walk_card4_desc")) + '</p></div>' +
      '</div>';
  }

  document.getElementById("btnWizPrev").addEventListener("click", function () {
    const curId = (DATA && DATA.wizard && DATA.wizard.step) || "models";
    const idx = WIZ_STEPS.findIndex(function (s) { return s.id === curId; });
    if (idx > 0) post({ type: "set_wizard_step", step: WIZ_STEPS[idx - 1].id });
  });
  document.getElementById("btnWizSkip").addEventListener("click", function () {
    post({ type: "close_modal" });
  });
  document.getElementById("btnWizNext").addEventListener("click", function () {
    const curId = (DATA && DATA.wizard && DATA.wizard.step) || "models";
    const wizDraft = DATA && DATA.wizard && DATA.wizard.draft;
    if (curId === "create" && draftState.name.trim()) {
      if (wizDraft && wizDraft.created) {
        const changed =
          draftState.name.trim() !== String(wizDraft.name || "").trim() ||
          draftState.address.trim() !== String(wizDraft.address || "").trim() ||
          draftState.personality.trim() !== String(wizDraft.personality || "").trim() ||
          draftState.scenario.trim() !== String(wizDraft.scenario || "").trim();
        if (changed) {
          post({
            type: "update_character_profile",
            name: draftState.name.trim(),
            address: draftState.address.trim(),
            personality: draftState.personality.trim(),
            scenario: draftState.scenario.trim()
          });
        }
      } else {
        // Backend advances to her_voice strictly on Ok(()) so failed creation never skips Step 2.
        post({
          type: "create_character",
          name: draftState.name.trim(),
          address: draftState.address.trim(),
          personality: draftState.personality.trim(),
          scenario: draftState.scenario.trim(),
          avatar_data_url: draftState.avatar_data_url
        });
        return;
      }
    }
    const idx = WIZ_STEPS.findIndex(function (s) { return s.id === curId; });
    if (idx >= 0 && idx + 1 < WIZ_STEPS.length) {
      post({ type: "set_wizard_step", step: WIZ_STEPS[idx + 1].id });
    } else {
      post({ type: "complete_wizard" });
    }
  });

  /* Mind Inspector & Her PC Views */
  function renderInspector(pane) {
    document.getElementById("modalTitle").textContent = t("main.what_she_thinks");
    document.getElementById("modalSub").textContent = DATA.character.display_name;
    document.getElementById("btnRedetect").style.display = "none";
    const ins = DATA.inspector;
    pane.innerHTML =
      '<div class="card">' +
        '<div class="chip-wrap"><span class="badge accent">' + escapeHtml(DATA.awake ? t("main.inspector_awake") : t("main.resting")) + '</span>' +
          DATA.moods.map(function (m) { return '<span class="badge">' + escapeHtml(m) + '</span>'; }).join("") + '</div>' +
        '<div style="font-size:15px;line-height:1.6;">' + escapeHtml(ins.current_thought || t("main.inspector_calm")) + '</div>' +
        (ins.interpretation ? '<div class="row-desc">' + escapeHtml(t("main.inspector_interp")) + ': ' + escapeHtml(ins.interpretation) + '</div>' : '') +
        (ins.next_seed ? '<div class="row-desc">' + escapeHtml(t("main.inspector_next")) + ': ' + escapeHtml(ins.next_seed) + '</div>' : '') +
      '</div>' +
      (ins.unsaid.length > 0
        ? '<div class="sec-title">' + escapeHtml(t("main.inspector_unsaid")) + '</div><div class="card">' +
          ins.unsaid.map(function (u) {
            return '<div class="row-col"><span class="badge">' + escapeHtml(u.reason) + ' ' + escapeHtml(u.time) + '</span><span style="font-size:13px;">' + escapeHtml(u.text || u.about) + '</span></div>';
          }).join('<div class="divider"></div>') + '</div>'
        : '') +
      '<div class="sec-title">' + escapeHtml(t("main.inspector_recent")) + '</div>' +
      '<div class="card">' +
        (ins.thoughts.length === 0
          ? '<div class="row-desc">' + escapeHtml(t("main.inspector_empty")) + '</div>'
          : ins.thoughts.map(function (th) {
              const replyTxt = th.reply_summary || th.reply || "";
              const rawTxt = th.raw || "";
              return '<div class="row-col">' +
                '<div class="row"><span class="badge accent">' + escapeHtml(th.trigger) + '</span><span class="row-desc">' + escapeHtml(th.spoke) + ' &middot; ' + escapeHtml(th.time) + '</span></div>' +
                '<div style="font-size:13.5px;">' + escapeHtml(th.inner_thought) + '</div>' +
                (th.interpretation ? '<div class="row-desc">' + escapeHtml(t("main.inspector_interp")) + ': ' + escapeHtml(th.interpretation) + '</div>' : '') +
                (replyTxt ? '<div class="row-desc" style="color:var(--text-primary);">' + escapeHtml(t("main.inspector_reply")) + ': ' + escapeHtml(replyTxt) + '</div>' : '') +
                (th.next_seed ? '<div class="row-desc">' + escapeHtml(t("main.inspector_next")) + ': ' + escapeHtml(th.next_seed) + '</div>' : '') +
                (rawTxt
                  ? '<details style="margin-top:4px;"><summary class="row-desc" style="cursor:pointer;">' + escapeHtml(t("main.inspector_raw_toggle")) + '</summary>' +
                    '<pre style="margin-top:6px;padding:8px 10px;border-radius:10px;background:var(--input-bg);font-size:11.5px;white-space:pre-wrap;word-break:break-word;max-height:240px;overflow:auto;">' + escapeHtml(rawTxt) + '</pre></details>'
                  : '') +
              '</div>';
            }).join('<div class="divider"></div>')) +
      '</div>';
  }

  function renderHerPc(pane) {
    document.getElementById("modalTitle").textContent = t("main.her_pc");
    document.getElementById("modalSub").textContent = DATA.her_pc.summary;
    document.getElementById("btnRedetect").style.display = "none";
    const pc = DATA.her_pc;
    pane.innerHTML =
      '<div class="card">' +
        '<div class="row-label">' + escapeHtml(pc.summary) + '</div>' +
        (pc.last_url ? '<div class="row-desc">' + escapeHtml(pc.last_url) + '</div>' : '') +
        (pc.screenshot_data_url
          ? '<img src="' + pc.screenshot_data_url + '" style="width:100%;max-height:360px;object-fit:contain;border-radius:14px;border:1px solid var(--divider);">'
          : '<div class="row-desc">' + escapeHtml(t("main.her_pc_no_shot")) + '</div>') +
      '</div>' +
      '<div class="sec-title">' + escapeHtml(t("main.her_pc_actions")) + '</div>' +
      '<div class="card">' +
        (pc.recent_actions.length === 0
          ? '<div class="row-desc">' + escapeHtml(t("main.her_pc_no_actions")) + '</div>'
          : pc.recent_actions.map(function (a) {
              return '<div style="font-size:12.5px;"><strong style="color:var(--accent-warm);">' + escapeHtml(a.action) + '</strong> ' + escapeHtml(a.detail) + '</div>';
            }).join("")) +
      '</div>';
  }

  function renderAll() {
    closeActiveGlassSelect(false);
    if (!DATA) return;
    document.body.setAttribute("data-theme", DATA.theme || "dark");
    const settingsShell = document.getElementById("settingsShell");
    const wizSteps = document.getElementById("wizardSteps");
    const wizBody = document.getElementById("wizardBody");
    const wizFooter = document.getElementById("wizardFooter");
    const singlePane = document.getElementById("singlePane");

    settingsShell.style.display = "none";
    wizSteps.style.display = "none";
    wizBody.style.display = "none";
    wizFooter.style.display = "none";
    singlePane.style.display = "none";

    const wizSessionId = DATA.wizard && DATA.wizard.session_id;
    if (wizSessionId !== undefined && wizSessionId !== lastWizardSessionId) {
      resetDraftState();
      lastWizardSessionId = wizSessionId;
    }

    if (DATA.mode === "settings") {
      settingsShell.style.display = "flex";
      renderSettings();
    } else if (DATA.mode === "wizard") {
      wizSteps.style.display = "flex";
      wizBody.style.display = "block";
      wizFooter.style.display = "flex";
      renderWizard();
    } else if (DATA.mode === "inspector") {
      singlePane.style.display = "flex";
      renderInspector(singlePane);
    } else if (DATA.mode === "her_pc") {
      singlePane.style.display = "flex";
      renderHerPc(singlePane);
    }
  }

  window.__wifePush = function (payload) {
    if (!payload) return;
    if (payload.i18n) I18N = payload.i18n;
    DATA = payload;
    renderAll();
  };

  window.__wifeToast = function (msg) {
    showToast(msg);
  };

  post({ type: "ready", view: "modal" });
})();
