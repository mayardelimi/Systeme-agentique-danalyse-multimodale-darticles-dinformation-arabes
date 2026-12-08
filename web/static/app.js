(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const appEl = $("app");
  const form = $("analyze-form");
  const contentEl = $("content");
  const imageEl = $("image");
  const slotImg = $("slot-img");
  const attachment = $("attachment");
  const fileNameEl = $("file-name");
  const fileSizeEl = $("file-size");
  const submitBtn = $("submit-btn");
  const formError = $("form-error");
  const welcome = $("welcome");
  const thread = $("thread");
  const scroller = $("scroll");
  const historyEl = $("history");
  const tpl = $("result-tpl");

  let selectedFile = null;
  let previewUrl = null;
  let stepTimer = null;
  let busy = false;
  let history = [];             // server summaries, newest first
  const inThread = new Map();   // history id -> user message element in the current thread
  let currentId = null;

  /* ---------------- sample articles ---------------- */
  const SAMPLES = {
    eco: "أعلن البنك المركزي اليوم عن ارتفاع معدل النمو الاقتصادي إلى أربعة في المئة خلال الربع الثالث من السنة، مدفوعا بزيادة الصادرات غير النفطية وتحسن أداء قطاع الخدمات. وأكد محافظ البنك أن السياسة النقدية ستبقى داعمة للاستثمار مع مراقبة مستويات التضخم عن كثب.",
    sport: "فاز المنتخب الوطني لكرة القدم على نظيره المغربي بهدفين مقابل هدف في المباراة النهائية لكأس العرب التي أقيمت مساء أمس في الدوحة، وسجل المهاجم رياض محرز هدف الفوز في الدقيقة الثمانين وسط احتفالات جماهيرية كبيرة.",
    health: "أطلقت وزارة الصحة حملة وطنية للتلقيح ضد الأنفلونزا الموسمية تستهدف الأطفال وكبار السن والمصابين بالأمراض المزمنة، وأكد الوزير أن اللقاحات متوفرة مجانا في جميع المراكز الصحية عبر الولايات ابتداء من الأسبوع المقبل.",
    politics: "اختتمت القمة العربية أعمالها في الجزائر بإصدار بيان ختامي يدعو إلى تعزيز العمل العربي المشترك ودعم القضية الفلسطينية، وشارك في القمة عدد من القادة والرؤساء الذين ناقشوا الأوضاع الأمنية والاقتصادية في المنطقة.",
  };

  function loadSample(key) {
    if (!SAMPLES[key]) return;
    contentEl.value = SAMPLES[key];
    onTextInput();
    contentEl.focus();
    closeMenu();
  }

  /* ---------------- health ---------------- */
  let toolNames = [];
  async function checkHealth() {
    const pill = $("health");
    const txt = $("health-text");
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      if (r.ok && d.status === "ok") {
        toolNames = d.mcp_tools || [];
        pill.className = "health ok";
        txt.textContent = `MCP prêt · ${toolNames.length} outils`;
        pill.title = d.model ? `Modèle : ${d.model}` : "";
        if (d.default_mode) setMode(d.default_mode);
      } else {
        pill.className = "health err";
        txt.textContent = "MCP indisponible";
        pill.title = d.error || "";
      }
    } catch {
      pill.className = "health err";
      txt.textContent = "Serveur hors ligne";
    }
  }

  /* ---------------- text input ---------------- */
  const wordCount = (s) => (s.trim() ? s.trim().split(/\s+/).length : 0);
  function autoGrow() {
    contentEl.style.height = "";
    if (contentEl.value) contentEl.style.height = Math.min(contentEl.scrollHeight, 220) + "px";
  }
  function refreshSend() {
    submitBtn.classList.toggle("ready", !!contentEl.value.trim() || !!selectedFile);
  }
  function onTextInput() {
    const n = wordCount(contentEl.value);
    $("word-count").textContent = `${n} mot${n > 1 ? "s" : ""}`;
    contentEl.dir = /[؀-ۿ]/.test(contentEl.value) ? "rtl" : "auto";
    autoGrow();
    refreshSend();
  }
  contentEl.addEventListener("input", onTextInput);
  contentEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); form.requestSubmit(); }
  });
  $("clear-text").addEventListener("click", () => { contentEl.value = ""; onTextInput(); contentEl.focus(); });

  /* ---------------- image input ---------------- */
  const ALLOWED = /\.(jpe?g|png|webp|bmp|gif)$/i;
  const fmtSize = (b) => (b > 1048576 ? `${(b / 1048576).toFixed(1)} Mo` : `${Math.max(1, Math.round(b / 1024))} Ko`);

  function setImage(file) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    selectedFile = null;
    if (file) {
      if (!ALLOWED.test(file.name || "") && !/^image\//.test(file.type)) {
        showError("Format d'image non supporté. Utilisez JPG, PNG, WEBP, BMP ou GIF.");
        imageEl.value = "";
        refreshSend();
        return;
      }
      if (file.size > 15 * 1024 * 1024) {
        showError("L'image dépasse 15 Mo.");
        imageEl.value = "";
        refreshSend();
        return;
      }
      selectedFile = file;
      previewUrl = URL.createObjectURL(file);
      slotImg.src = previewUrl;
      fileNameEl.textContent = file.name || "image collée";
      fileSizeEl.textContent = fmtSize(file.size);
      attachment.classList.remove("hidden");
      hideError();
    } else {
      slotImg.removeAttribute("src");
      attachment.classList.add("hidden");
      imageEl.value = "";
    }
    refreshSend();
  }

  imageEl.addEventListener("change", () => setImage(imageEl.files && imageEl.files[0]));
  $("clear-image").addEventListener("click", () => setImage(null));
  $("attach-btn").addEventListener("click", () => imageEl.click());

  // drag & drop anywhere on the main area
  const overlay = $("drop-overlay");
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && [...(e.dataTransfer.types || [])].includes("Files");
  document.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; overlay.classList.remove("hidden"); });
  document.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  document.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) overlay.classList.add("hidden"); });
  document.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    overlay.classList.add("hidden");
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) setImage(f);
  });
  document.addEventListener("paste", (e) => {
    const items = (e.clipboardData && e.clipboardData.items) || [];
    for (const it of items) {
      if (it.kind === "file" && it.type.startsWith("image/")) {
        const f = it.getAsFile();
        if (f) { e.preventDefault(); setImage(new File([f], f.name || "image-collee.png", { type: f.type })); }
        return;
      }
    }
  });

  /* ---------------- chrome: panel, menus, search ---------------- */
  function togglePanel(force) {
    const open = force ?? !appEl.classList.contains("panel-open");
    appEl.classList.toggle("panel-open", open);
    $("nav-history").classList.toggle("active", open);
  }
  $("toggle-panel").addEventListener("click", () => togglePanel());
  $("nav-history").addEventListener("click", () => togglePanel());
  $("panel-close").addEventListener("click", () => togglePanel(false));
  $("nav-chat").addEventListener("click", () => { togglePanel(false); contentEl.focus(); });
  $("nav-agents").addEventListener("click", () => resetChat());
  $("nav-settings").addEventListener("click", (e) => { e.stopPropagation(); openModeMenu(); });
  $("mode-btn").addEventListener("click", () => {
    const sel = $("mode");
    setMode(sel.options[(sel.selectedIndex + 1) % sel.options.length].value);
    toast(`Mode : ${modeText()}`);
  });

  /* ---------------- mode dropdown ---------------- */
  const modeSel = $("mode");
  const modeTrigger = $("mode-trigger");
  const modeMenu = $("mode-menu");
  const modeOpts = [...modeMenu.querySelectorAll(".mode-opt")];
  const modeText = (v) => {
    const o = [...modeSel.options].find((x) => x.value === (v || modeSel.value));
    return o ? o.text : v || modeSel.value;
  };
  function setMode(v) {
    if (![...modeSel.options].some((o) => o.value === v)) return;
    modeSel.value = v;
    $("mode-label").textContent = modeText(v);
    modeOpts.forEach((o) => o.setAttribute("aria-selected", String(o.dataset.value === v)));
  }
  function openModeMenu() {
    modeMenu.classList.remove("hidden");
    modeTrigger.setAttribute("aria-expanded", "true");
    (modeOpts.find((o) => o.dataset.value === modeSel.value) || modeOpts[0]).focus();
  }
  function closeModeMenu(refocus) {
    if (modeMenu.classList.contains("hidden")) return;
    modeMenu.classList.add("hidden");
    modeTrigger.setAttribute("aria-expanded", "false");
    if (refocus) modeTrigger.focus();
  }
  modeTrigger.addEventListener("click", (e) => {
    e.stopPropagation();
    modeMenu.classList.contains("hidden") ? openModeMenu() : closeModeMenu();
  });
  modeOpts.forEach((o) => o.addEventListener("click", () => { setMode(o.dataset.value); closeModeMenu(true); }));
  modeMenu.addEventListener("keydown", (e) => {
    const i = modeOpts.indexOf(document.activeElement);
    if (e.key === "ArrowDown") { e.preventDefault(); modeOpts[(i + 1) % modeOpts.length].focus(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); modeOpts[(i - 1 + modeOpts.length) % modeOpts.length].focus(); }
    else if (e.key === "Escape") { e.preventDefault(); closeModeMenu(true); }
    else if (e.key === "Tab") closeModeMenu();
  });
  document.addEventListener("click", (e) => { if (!$("mode-pick").contains(e.target)) closeModeMenu(); });
  setMode(modeSel.value);
  const showTools = () => toast(toolNames.length ? `Outils MCP : ${toolNames.join(", ")}` : "Outils MCP indisponibles.", true);
  $("all-tools").addEventListener("click", showTools);
  $("nav-tools").addEventListener("click", showTools);

  const menu = $("examples-menu");
  function closeMenu() { menu.classList.add("hidden"); }
  $("examples-btn").addEventListener("click", (e) => { e.stopPropagation(); menu.classList.toggle("hidden"); });
  document.addEventListener("click", (e) => { if (!menu.contains(e.target)) closeMenu(); });
  menu.querySelectorAll("[data-sample]").forEach((b) => b.addEventListener("click", () => loadSample(b.dataset.sample)));
  $("agents").querySelectorAll(".agent-card").forEach((card) => card.addEventListener("click", () => {
    if (card.dataset.action === "image") imageEl.click();
    else loadSample(card.dataset.sample);
  }));

  const searchEl = $("search");
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); searchEl.focus(); searchEl.select(); }
    if (e.key === "Escape") { closeMenu(); if (document.activeElement === searchEl) searchEl.blur(); }
  });
  searchEl.addEventListener("input", () => {
    if (searchEl.value.trim()) togglePanel(true);
    renderHistory();
  });

  $("new-chat").addEventListener("click", () => resetChat());
  function clearThread() {
    thread.innerHTML = "";
    inThread.clear();
    currentId = null;
  }
  function resetChat() {
    if (busy) return;
    clearThread();
    thread.classList.add("hidden");
    welcome.classList.remove("hidden");
    renderHistory();
    contentEl.value = "";
    setImage(null);
    onTextInput();
    hideError();
    contentEl.focus();
  }

  /* ---------------- history (server-side) ---------------- */
  const COH_LABEL = { coherence_elevee: "élevée", coherence_faible: "faible", indeterminee: "indéterminée" };
  function dayLabel(d) {
    const today = new Date(); today.setHours(0, 0, 0, 0);
    const day = new Date(d); day.setHours(0, 0, 0, 0);
    const diff = Math.round((today - day) / 86400000);
    if (diff === 0) return "Aujourd'hui";
    if (diff === 1) return "Hier";
    if (diff < 7) return "7 derniers jours";
    return day.toLocaleDateString("fr-FR", { month: "long", year: "numeric" });
  }
  function historySub(h) {
    const t = new Date(h.created_at).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
    const both = h.has_image && h.title; // the title is derived from the text, so empty means no text
    const coh = both ? ` · cohérence ${COH_LABEL[h.coherence] || "indéterminée"}` : "";
    return `${h.categorie || "—"}${coh} · ${t}`;
  }

  async function loadHistory() {
    try {
      const r = await fetch("/api/history");
      if (!r.ok) throw new Error();
      history = (await r.json()).items || [];
    } catch {
      history = [];
    }
    renderHistory();
  }

  function renderHistory() {
    const q = searchEl.value.trim().toLowerCase();
    historyEl.innerHTML = "";
    const items = history.filter((h) => !q || `${h.title} ${h.categorie || ""} ${h.mode}`.toLowerCase().includes(q));
    let lastDay = null;
    for (const h of items) {
      const day = dayLabel(h.created_at);
      if (day !== lastDay) {
        const hd = document.createElement("li");
        hd.className = "h-day";
        hd.textContent = day;
        historyEl.appendChild(hd);
        lastDay = day;
      }
      const li = document.createElement("li");
      if (h.id === currentId || inThread.has(h.id)) li.classList.add("current");
      const b = document.createElement("button");
      b.type = "button";
      b.className = "h-open";
      const t = document.createElement("strong");
      t.textContent = h.title || (h.has_image ? "Analyse d'image" : "Analyse");
      t.dir = "auto";
      const s = document.createElement("small");
      s.textContent = historySub(h);
      b.append(t, s);
      b.addEventListener("click", () => openEntry(h.id));
      const del = document.createElement("button");
      del.type = "button";
      del.className = "h-del";
      del.title = "Supprimer de l'historique";
      del.setAttribute("aria-label", "Supprimer de l'historique");
      del.innerHTML = '<svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>';
      del.addEventListener("click", () => deleteEntry(h));
      li.append(b, del);
      historyEl.appendChild(li);
    }
    $("history-empty").classList.toggle("hidden", items.length > 0);
    $("history-empty").textContent = history.length ? "Aucun résultat." : "Aucune analyse pour l'instant.";
  }

  async function openEntry(id) {
    if (inThread.has(id)) {
      inThread.get(id).scrollIntoView({ behavior: "smooth", block: "start" });
      return;
    }
    if (busy) return;
    try {
      const r = await fetch(`/api/history/${encodeURIComponent(id)}`);
      if (!r.ok) throw new Error(r.status === 404 ? "Cette analyse n'existe plus." : `Erreur HTTP ${r.status}`);
      const entry = await r.json();
      clearThread();
      welcome.classList.add("hidden");
      thread.classList.remove("hidden");
      const imgUrl = entry.has_image ? `/api/history/${encodeURIComponent(id)}/image` : null;
      const userMsg = addUserMessage(entry.text, imgUrl, entry.mode);
      renderResult(entry.result, imgUrl, null);
      inThread.set(id, userMsg);
      currentId = id;
      renderHistory();
      scroller.scrollTop = 0;
      if (window.matchMedia("(max-width: 900px)").matches) togglePanel(false);
    } catch (err) {
      showError(err.message || "Impossible d'ouvrir cette analyse.");
      loadHistory();
    }
  }

  async function deleteEntry(h) {
    if (!confirm(`Supprimer définitivement cette analyse de l'historique ?\n\n« ${(h.title || "Analyse d'image").slice(0, 60)} »`)) return;
    try {
      const r = await fetch(`/api/history/${encodeURIComponent(h.id)}`, { method: "DELETE" });
      if (!r.ok && r.status !== 404) throw new Error(`Erreur HTTP ${r.status}`);
      history = history.filter((x) => x.id !== h.id);
      renderHistory();
    } catch (err) {
      showError(`Suppression impossible : ${err.message}`);
    }
  }

  /* ---------------- helpers ---------------- */
  let toastTimer = null;
  function showError(msg) { formError.textContent = msg; formError.style.cssText = ""; formError.classList.remove("hidden"); clearTimeout(toastTimer); }
  function hideError() { formError.classList.add("hidden"); }
  function toast(msg, long) {
    formError.textContent = msg;
    formError.style.cssText = "background:rgba(239,236,255,.92);color:#4c3fbf;border-color:#dcd7ff";
    formError.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(hideError, long ? 5000 : 1800);
  }

  const COH = {
    coherence_elevee: { label: "élevée", cls: "high" },
    coherence_faible: { label: "faible", cls: "low" },
    indeterminee: { label: "indéterminée", cls: "mid" },
  };

  const fmtPct = (v) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1).replace(".", ",")} %`);

  function tag(text, sub, cls = "tag") {
    const el = document.createElement("span");
    el.className = cls;
    el.textContent = text;
    if (sub) {
      const s = document.createElement("small");
      s.textContent = sub;
      el.appendChild(s);
    }
    return el;
  }

  function entityNames(at) {
    return Array.isArray(at.entites) ? at.entites.map((e) => (typeof e === "string" ? e : e.texte)).filter(Boolean) : [];
  }

  /* Coherence is only meaningful when the analysis had both a text and an image. */
  function hasBothInputs(d) {
    return Boolean((d.pretraitement || d.categorie_texte) && d.article && d.article.image_path);
  }

  /* Alerts that only restate that one input was not provided. */
  const SINGLE_INPUT_ALERTS = [
    /cohérence texte-image non évaluée/,
    /^Aucune image associée à l'article/,
    /^Texte de l'article absent/,
    /^(classification|analyse)_texte_indisponible: article text is missing/,
  ];

  /* Map the agent's full result to the compact JSON the project specifies. */
  const REVIEW_REASONS = {
    injection_prompt_article: "injection de prompt détectée dans l'article (analyse sans LLM)",
    injection_prompt_image: "injection de prompt détectée dans la description de l'image",
    confiance_texte_faible: "catégorie du texte incertaine",
    confiance_image_faible: "catégorie de l'image incertaine",
    texte_non_classe: "texte non classé (hors périmètre, p. ex. non arabe)",
    confiance_faible: "confiance insuffisante pour juger la cohérence",
  };

  function toSimpleJson(d) {
    const ct = d.categorie_texte || null;
    const at = d.analyse_texte || {};
    const ai = d.analyse_image || null;
    const coh = d.coherence || {};
    return {
      categorie_texte: ct ? ct.categorie : null,
      confiance_texte: ct ? Math.round(ct.confiance * 100) / 100 : null,
      entites: entityNames(at),
      description_image: ai ? ai.description || null : null,
      categorie_image: ai ? ai.categorie_visuelle || null : null,
      coherence_texte_image: hasBothInputs(d) ? (COH[coh.statut] || COH.indeterminee).label : null,
      synthese: d.synthese || "",
      verification_humaine_requise: !!(d.meta && d.meta.revue_humaine_requise),
      categorie_validee_par_humain: !!(ct && ct.source === "humain"),
    };
  }

  function highlightJson(obj) {
    const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return esc(JSON.stringify(obj, null, 2)).replace(
      /("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
      (m) => {
        let c = "n";
        if (m.startsWith('"')) c = /:$/.test(m) ? "k" : "s";
        else if (/true|false|null/.test(m)) c = "b";
        return `<span class="${c}">${m}</span>`;
      }
    );
  }

  function scrollToBottom() { scroller.scrollTop = scroller.scrollHeight; }

  /* ---------------- thread messages ---------------- */
  function addUserMessage(text, imgUrl, mode) {
    const msg = document.createElement("div");
    msg.className = "msg msg-user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (imgUrl) {
      const im = document.createElement("img");
      im.src = imgUrl;
      im.alt = "Photographie jointe";
      bubble.appendChild(im);
    }
    if (text) {
      const p = document.createElement("p");
      p.textContent = text;
      p.dir = "auto";
      if (text.length < 280) p.classList.add("short");
      bubble.appendChild(p);
    }
    const meta = document.createElement("small");
    meta.textContent = `${text ? wordCount(text) + " mots" : "Image seule"} · mode ${modeText(mode)}`;
    bubble.appendChild(meta);
    msg.appendChild(bubble);
    thread.appendChild(msg);
    return msg;
  }

  function addTyping(hasText, hasImage) {
    const steps = [];
    if (hasText) steps.push("Prétraitement du texte", "Classification du texte", "Extraction des mots-clés et du résumé");
    if (hasImage) steps.push("Description de l'image (BLIP)", "Classification visuelle (CLIP)");
    if (hasText && hasImage) steps.push("Vérification de la cohérence texte–image");
    steps.push("Rédaction de la synthèse");

    const msg = document.createElement("div");
    msg.className = "msg msg-ai";
    msg.innerHTML = `<div class="avatar-ai" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M12 3l1.8 4.6L18.5 9l-4.7 1.5L12 15l-1.8-4.5L5.5 9l4.7-1.4Z"/></svg></div>
      <div class="typing"><div class="dots"><i></i><i></i><i></i></div><span class="typing-step"></span></div>`;
    const stepEl = msg.querySelector(".typing-step");
    let i = 0;
    stepEl.textContent = steps[0];
    stepTimer = setInterval(() => { i = Math.min(i + 1, steps.length - 1); stepEl.textContent = steps[i]; }, 2200);
    thread.appendChild(msg);
    return msg;
  }

  function buildResult(d, imgUrl) {
    const node = tpl.content.firstElementChild.cloneNode(true);
    const q = (cls) => node.querySelector("." + cls);
    const simple = toSimpleJson(d);
    const ct = d.categorie_texte || null;
    const at = d.analyse_texte || {};
    const ai = d.analyse_image || null;
    const coh = d.coherence || {};
    const meta = d.meta || {};
    const tr = meta.trace || {};
    const c = COH[coh.statut] || COH.indeterminee;

    // header
    const rub = [simple.categorie_texte, simple.categorie_image].filter(Boolean);
    q("r-rubrique").textContent = rub.length ? [...new Set(rub)].join(" / ") : "Non classée";
    const stamp = q("r-stamp");
    stamp.textContent = `Cohérence ${c.label}`;
    stamp.classList.add(c.cls);
    const both = hasBothInputs(d);
    stamp.classList.toggle("hidden", !both);
    q("coh").classList.toggle("hidden", !both);
    const latency = (tr.latence_outils_ms || 0) + (tr.latence_llm_ms || 0);
    q("r-byline").textContent =
      `mode ${meta.mode || "—"}` +
      (latency ? ` · ${(latency / 1000).toFixed(1).replace(".", ",")} s` : "") +
      (meta.synthese_source ? ` · synthèse ${meta.synthese_source}` : "");
    q("r-synthese").textContent = d.synthese || "";
    const reasons = meta.motifs_revue || [];
    q("r-review").classList.toggle("hidden", !meta.revue_humaine_requise);
    q("r-review-why").textContent = reasons.map((r) => REVIEW_REASONS[r] || r).join(" · ");

    // text card
    const hadText = !!(ct || d.pretraitement);
    q("r-text-cat").textContent = ct ? ct.categorie : hadText ? "Non classé" : "Sans texte";
    q("r-text-conf").textContent = ct ? (ct.source === "humain" ? `choisie par vous (modèle : ${fmtPct(ct.confiance_modele)})` : fmtPct(ct.confiance)) : "—";
    for (const it of (ct && ct.top3) || []) {
      const li = document.createElement("li");
      const a = document.createElement("span"); a.textContent = it.category ?? it.categorie;
      const b = document.createElement("span"); b.textContent = fmtPct(it.confidence ?? it.confiance);
      li.append(a, b);
      q("r-top3").appendChild(li);
    }
    const ents = q("r-entities");
    if (Array.isArray(at.entites) && at.entites.length) {
      for (const e of at.entites) ents.appendChild(typeof e === "string" ? tag(e) : tag(e.texte, e.type));
    } else {
      ents.appendChild(tag(at.entites === null || at.entites === undefined ? "Reconnaissance d'entités non calculée" : "Aucune entité détectée", null, "tag tag-empty"));
    }
    const kws = q("r-keywords");
    if ((at.mots_cles || []).length) at.mots_cles.forEach((k) => kws.appendChild(tag(k)));
    else kws.appendChild(tag("Aucun mot-clé", null, "tag tag-empty"));
    q("r-summary").textContent = at.resume || (hadText ? "Résumé indisponible." : "Aucun texte fourni — analyse fondée sur l'image seule.");

    // image card
    const img = q("r-img");
    const none = q("r-img-none");
    if (ai && imgUrl) {
      img.src = imgUrl;
      img.classList.remove("hidden");
      none.classList.add("hidden");
    } else {
      none.textContent = ai ? "Photographie analysée" : "Pas de photographie";
    }
    q("r-img-desc").textContent = ai ? (ai.description || "description indisponible") : "aucune image jointe.";
    q("r-img-cat").textContent = ai ? ai.categorie_visuelle || "—" : "—";
    q("r-img-conf").textContent = ai ? fmtPct(ai.confiance) : "—";
    q("r-img-generic").textContent = ai ? (ai.generique ? "Oui" : "Non") : "—";

    // coherence
    const verdict = q("r-coh-label");
    verdict.textContent = c.label;
    verdict.classList.add(c.cls);
    const sim = coh.similarite_clip;
    q("r-clip").textContent = sim === null || sim === undefined ? "N/A" : sim.toFixed(3).replace(".", ",");
    q("r-coh-expl").textContent = coh.explication || "Pas d'explication disponible.";
    q("r-coh-compat").textContent = coh.compatibilite_categories || "—";

    // alerts
    const alerts = (d.alertes || []).filter((a) => both || !SINGLE_INPUT_ALERTS.some((re) => re.test(a)));
    alerts.forEach((a) => { const li = document.createElement("li"); li.textContent = a; q("r-alerts").appendChild(li); });
    q("r-alerts-wrap").classList.toggle("hidden", alerts.length === 0);

    // json
    q("r-json").innerHTML = highlightJson(simple);
    q("r-raw").innerHTML = highlightJson(d);
    q("r-mode").textContent = meta.mode || "—";
    q("r-schema").textContent = meta.schema_valide ? "Valide (Pydantic)" : meta.schema_valide === false ? "Invalide" : "—";
    q("r-latency").textContent = `outils ${tr.latence_outils_ms ?? "—"} ms · LLM ${tr.latence_llm_ms ?? "—"} ms`;
    q("r-cost").textContent = typeof tr.cout_usd === "number"
      ? `${tr.cout_usd.toFixed(6)} $ · ${tr.tokens ?? 0} jetons` + (tr.appels_llm_sans_prix ? " (prix inconnu pour certains appels)" : "")
      : "—";
    q("r-tools").textContent = (meta.outils_appeles_par_llm || []).join(", ") || "aucun";

    q("r-copy").addEventListener("click", async (e) => {
      e.preventDefault(); e.stopPropagation();
      try {
        await navigator.clipboard.writeText(JSON.stringify(simple, null, 2));
        e.target.textContent = "Copié ✓";
        setTimeout(() => (e.target.textContent = "Copier"), 1500);
      } catch { /* clipboard blocked */ }
    });

    // animate bars once mounted
    requestAnimationFrame(() => requestAnimationFrame(() => {
      q("r-text-bar").style.width = ct ? `${Math.round(ct.confiance * 100)}%` : "0";
      const clipPct = sim === null || sim === undefined ? 0 : Math.max(0, Math.min(100, ((sim + 0.1) / 0.6) * 100));
      q("r-clip-bar").style.width = `${clipPct}%`;
    }));
    return { node, simple };
  }

  function renderResult(d, imgUrl, replaceEl) {
    const { node } = buildResult(d, imgUrl);
    if (replaceEl) replaceEl.replaceWith(node); else thread.appendChild(node);
    return node;
  }

  function errorMessage(msg, replaceEl) {
    const node = document.createElement("div");
    node.className = "msg msg-ai";
    node.innerHTML = `<div class="avatar-ai" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M12 3l1.8 4.6L18.5 9l-4.7 1.5L12 15l-1.8-4.5L5.5 9l4.7-1.4Z"/></svg></div><div class="err-card"></div>`;
    node.querySelector(".err-card").textContent = msg;
    replaceEl.replaceWith(node);
  }

  /* ---------------- human in the loop ---------------- */
  const CAT_FR = { culture: "Culture", finance: "Économie", medical: "Médecine", politics: "Politique",
                   religion: "Religion", sports: "Sport", tech: "Technologie" };
  const catLabel = (c) => CAT_FR[c] || c;

  /* Show the agent's question as a card in the thread; resolves with the chosen option value. */
  function askUser(question, beforeEl) {
    return new Promise((resolve) => {
      const node = document.createElement("div");
      node.className = "msg msg-ai";
      node.innerHTML = `<div class="avatar-ai" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M12 3l1.8 4.6L18.5 9l-4.7 1.5L12 15l-1.8-4.5L5.5 9l4.7-1.4Z"/></svg></div>
        <div class="ask-card" role="group"><span class="ask-kicker">Votre avis est nécessaire</span><p class="ask-q"></p><p class="ask-ctx"></p><div class="ask-options"></div></div>`;
      const card = node.querySelector(".ask-card");
      card.setAttribute("aria-label", question.question);
      node.querySelector(".ask-q").textContent = question.question;
      const ctx = question.contexte || {};
      const ctxEl = node.querySelector(".ask-ctx");
      if (question.type === "quarantaine" && (ctx.extraits || []).length) { ctxEl.textContent = "Passage suspect : « " + ctx.extraits.join(" » · « ") + " »"; ctxEl.dir = "auto"; }
      else ctxEl.remove();
      const box = node.querySelector(".ask-options");
      question.options.forEach((o, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "ask-opt";
        const isCat = question.type === "categorie_texte" && o.value !== "incertain";
        const label = document.createElement("span");
        label.className = "ask-label";
        label.textContent = (isCat ? `${i + 1}. ` : "") + (isCat ? catLabel(o.label) : o.label);
        b.appendChild(label);
        if (o.confiance !== undefined) {
          const c = document.createElement("span"); c.className = "ask-conf"; c.textContent = fmtPct(o.confiance);
          b.appendChild(c);
        }
        if (o.detail) {
          const d = document.createElement("small"); d.textContent = o.detail;
          b.appendChild(d);
        }
        if (o.value === question.default) b.classList.add("is-default");
        b.addEventListener("click", () => {
          box.querySelectorAll("button").forEach((x) => (x.disabled = true));
          b.classList.add("chosen");
          card.classList.add("answered");
          resolve(o.value);
        });
        box.appendChild(b);
      });
      thread.insertBefore(node, beforeEl);
      scrollToBottom();
      box.querySelector("button").focus({ preventScroll: true });
    });
  }

  /* /api/analyze answers 202 + a question while the agent waits for the user; loop until the result. */
  async function analyzeWithHuman(fd, typing) {
    let resp = await fetch("/api/analyze", { method: "POST", body: fd });
    let data = await resp.json().catch(() => ({}));
    while (resp.status === 202 && data.status === "question") {
      typing.classList.add("hidden");
      const answer = await askUser(data.question, typing);
      typing.classList.remove("hidden");
      scrollToBottom();
      resp = await fetch(`/api/analyze/${encodeURIComponent(data.session_id)}/answer`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question_id: data.question.id, answer }),
      });
      data = await resp.json().catch(() => ({}));
    }
    return { resp, data };
  }

  /* ---------------- submit ---------------- */
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (busy) return;
    hideError();
    const text = contentEl.value.trim();
    if (!text && !selectedFile) return showError("Collez un texte, ajoutez une photographie, ou les deux.");
    if (text && wordCount(text) < 5) return showError("Le texte doit contenir au moins 5 mots.");

    const fd = new FormData();
    if (text) fd.append("content", text);
    fd.append("mode", $("mode").value);
    fd.append("interactive", "true");
    if (selectedFile) fd.append("image", selectedFile, selectedFile.name || "image.png");

    // keep the image URL alive for this message; the composer gets a fresh slot
    const msgImgUrl = selectedFile ? URL.createObjectURL(selectedFile) : null;
    const hasImage = !!selectedFile;

    welcome.classList.add("hidden");
    thread.classList.remove("hidden");
    const userMsg = addUserMessage(text, msgImgUrl);
    const typing = addTyping(!!text, hasImage);
    scrollToBottom();

    contentEl.value = "";
    setImage(null);
    onTextInput();

    busy = true;
    submitBtn.disabled = true;
    try {
      const { resp, data } = await analyzeWithHuman(fd, typing);
      if (!resp.ok || data.error) {
        errorMessage(data.detail || data.message || data.error || `Erreur HTTP ${resp.status}`, typing);
        return;
      }
      renderResult(data, msgImgUrl, typing);
      if (data.history_id) {
        inThread.set(data.history_id, userMsg);
        currentId = data.history_id;
      }
      await loadHistory();
      userMsg.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      errorMessage(`Erreur réseau : ${err.message}`, typing);
    } finally {
      clearInterval(stepTimer);
      busy = false;
      submitBtn.disabled = false;
    }
  });

  window.__renderEdition = (d) => { // handy for debugging from the console
    welcome.classList.add("hidden");
    thread.classList.remove("hidden");
    return renderResult(d, null);
  };
  onTextInput();
  loadHistory();
  checkHealth();
})();
