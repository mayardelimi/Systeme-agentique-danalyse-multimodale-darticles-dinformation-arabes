(function () {
  const form = document.getElementById("analyze-form");
  const titleEl = document.getElementById("title");
  const contentEl = document.getElementById("content");
  const sourceEl = document.getElementById("source");
  const dateEl = document.getElementById("published_date");
  const modeEl = document.getElementById("mode");
  const imageEl = document.getElementById("image");
  const uploadPreview = document.getElementById("upload-preview");
  const uploadPreviewImg = document.getElementById("upload-preview-img");
  const submitBtn = document.getElementById("submit-btn");
  const clearBtn = document.getElementById("clear-btn");
  const formError = document.getElementById("form-error");
  const loadingBanner = document.getElementById("loading-banner");
  const emptyState = document.getElementById("empty-state");
  const dashboard = document.getElementById("dashboard");

  let currentPreviewUrl = null;
  let lastJson = null;

  async function checkHealth() {
    const dot = document.getElementById("health-dot");
    const txt = document.getElementById("health-text");
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      if (r.ok && d.status === "ok") {
        dot.className = "dot ok";
        txt.textContent = `MCP prêt (${d.mcp_tools.length} outils) · ${d.model}`;
      } else {
        dot.className = "dot err";
        txt.textContent = d.error || "Serveur MCP indisponible";
      }
    } catch {
      dot.className = "dot err";
      txt.textContent = "Backend inaccessible";
    }
  }

  imageEl.addEventListener("change", () => {
    if (currentPreviewUrl) {
      URL.revokeObjectURL(currentPreviewUrl);
      currentPreviewUrl = null;
    }
    const f = imageEl.files && imageEl.files[0];
    if (f) {
      currentPreviewUrl = URL.createObjectURL(f);
      uploadPreviewImg.src = currentPreviewUrl;
      uploadPreview.classList.remove("hidden");
    } else {
      uploadPreview.classList.add("hidden");
    }
  });

  clearBtn.addEventListener("click", () => {
    form.reset();
    formError.classList.add("hidden");
    uploadPreview.classList.add("hidden");
    if (currentPreviewUrl) {
      URL.revokeObjectURL(currentPreviewUrl);
      currentPreviewUrl = null;
    }
  });

  document.getElementById("copy-json-btn").addEventListener("click", async () => {
    if (!lastJson) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(lastJson, null, 2));
    } catch {
      // ignore clipboard restrictions
    }
  });

  function makeChip(text, cls = "chip") {
    const span = document.createElement("span");
    span.className = cls;
    span.textContent = text;
    return span;
  }

  function renderResult(data) {
    lastJson = data;
    emptyState.classList.add("hidden");
    dashboard.classList.remove("hidden");

    // D. Final synthesis
    document.getElementById("synth-text").textContent = data.synthese || "Aucune synthèse disponible.";
    const synthBadges = document.getElementById("synth-badges");
    synthBadges.innerHTML = "";
    const meta = data.meta || {};
    synthBadges.appendChild(makeChip(`source: ${meta.synthese_source || "-"}`, "badge badge-blue"));
    if (meta.image_utilisable_pour_synthese === false) {
      synthBadges.appendChild(makeChip("Image exclue de la synthèse", "badge badge-warn"));
    }
    if (meta.seuils_provisoires) {
      synthBadges.appendChild(makeChip("Seuils provisoires", "badge badge-muted"));
    }

    // C. Text-image coherence
    const coh = data.coherence || {};
    const cohBadge = document.getElementById("coh-badge");
    const st = coh.statut || "indeterminee";
    cohBadge.textContent = st;
    cohBadge.className = "badge " + (st === "coherence_elevee" ? "badge-ok" : st === "coherence_faible" ? "badge-err" : "badge-warn");

    const sim = coh.similarite_clip;
    document.getElementById("clip-score-val").textContent = sim !== null && sim !== undefined ? sim.toFixed(4) : "N/A";
    const clipPct = sim !== null && sim !== undefined ? Math.max(0, Math.min(100, ((sim + 0.1) / 0.6) * 100)) : 0;
    document.getElementById("clip-bar").style.width = `${clipPct}%`;
    document.getElementById("coh-compat").textContent = coh.compatibilite_categories || "-";
    document.getElementById("coh-rule").textContent = coh.regle || "-";
    document.getElementById("coh-expl").textContent = coh.explication || "-";

    const alertList = document.getElementById("alert-list");
    alertList.innerHTML = "";
    for (const al of data.alertes || []) {
      const li = document.createElement("li");
      const isCrit = al.toLowerCase().includes("incohérence") || al.toLowerCase().includes("injection") || al.toLowerCase().includes("faible");
      li.className = "alert-item" + (isCrit ? "" : " warn");
      li.textContent = al;
      alertList.appendChild(li);
    }

    // A. Text analysis
    const ct = data.categorie_texte;
    const catBadge = document.getElementById("text-cat-badge");
    if (ct) {
      catBadge.textContent = ct.categorie + (ct.faible_confiance ? " (faible conf.)" : "");
      catBadge.className = "badge " + (ct.faible_confiance ? "badge-warn" : "badge-blue");
      const pct = Math.round((ct.confiance || 0) * 1000) / 10;
      document.getElementById("text-conf-val").textContent = `${pct}%`;
      document.getElementById("text-conf-bar").style.width = `${pct}%`;
    } else {
      catBadge.textContent = "Indisponible";
      catBadge.className = "badge badge-muted";
      document.getElementById("text-conf-val").textContent = "-";
      document.getElementById("text-conf-bar").style.width = "0%";
    }

    const top3El = document.getElementById("text-top3");
    top3El.innerHTML = "";
    for (const item of (ct && ct.top3) || []) {
      top3El.appendChild(makeChip(`${item.category}: ${(item.confidence * 100).toFixed(1)}%`));
    }

    const at = data.analyse_texte || {};
    const kwEl = document.getElementById("text-keywords");
    kwEl.innerHTML = "";
    for (const k of at.mots_cles || []) {
      kwEl.appendChild(makeChip(k));
    }

    const entEl = document.getElementById("text-entities");
    entEl.innerHTML = "";
    if (at.entites === null || at.entites === undefined) {
      entEl.appendChild(makeChip("NER indisponible (null)", "badge badge-muted"));
    } else if (at.entites.length === 0) {
      entEl.appendChild(makeChip("Aucune entité détectée", "badge badge-muted"));
    } else {
      for (const e of at.entites) {
        entEl.appendChild(makeChip(`${e.texte} (${e.type || "?"})`));
      }
    }

    document.getElementById("text-summary").textContent = at.resume || "Résumé indisponible.";

    // B. Image analysis
    const ai = data.analyse_image;
    const resImg = document.getElementById("result-img");
    const noImgMsg = document.getElementById("img-none-msg");
    const imgCatBadge = document.getElementById("img-cat-badge");

    if (currentPreviewUrl && ai) {
      resImg.src = currentPreviewUrl;
      resImg.classList.remove("hidden");
    } else {
      resImg.classList.add("hidden");
    }

    if (ai) {
      noImgMsg.classList.add("hidden");
      imgCatBadge.textContent = ai.categorie_visuelle || "-";
      imgCatBadge.className = "badge " + (ai.generique ? "badge-warn" : "badge-blue");
      document.getElementById("img-desc").textContent = ai.description ? `${ai.description} (${ai.description_langue || "en"})` : "Indisponible";
      document.getElementById("img-conf").textContent = ai.confiance !== null && ai.confiance !== undefined ? `${(ai.confiance * 100).toFixed(1)}%` : "-";
      document.getElementById("img-generic").textContent = ai.generique ? "Oui (portrait / logo / archive)" : "Non";
    } else {
      noImgMsg.classList.remove("hidden");
      imgCatBadge.textContent = "Aucune image";
      imgCatBadge.className = "badge badge-muted";
      document.getElementById("img-desc").textContent = "-";
      document.getElementById("img-conf").textContent = "-";
      document.getElementById("img-generic").textContent = "-";
    }

    // E. Technical details
    const tr = meta.trace || {};
    document.getElementById("tech-mode").textContent = meta.mode || "-";
    document.getElementById("tech-schema").textContent = meta.schema_valide ? "Valide (Pydantic)" : "Invalide";
    document.getElementById("tech-llm-tools").textContent = (meta.outils_appeles_par_llm || []).join(", ") || "Aucun";
    document.getElementById("tech-orch-tools").textContent = (meta.outils_completes_par_orchestrateur || []).join(", ") || "Aucun";
    document.getElementById("tech-latency").textContent = `Outils: ${tr.latence_outils_ms ?? "-"} ms | LLM: ${tr.latence_llm_ms ?? "-"} ms (${tr.appels_llm ?? 0} appels)`;
    document.getElementById("json-view").textContent = JSON.stringify(data, null, 2);
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    formError.classList.add("hidden");

    const t = titleEl.value.trim();
    const c = contentEl.value.trim();
    if (!t) {
      formError.textContent = "Veuillez saisir un titre d'article.";
      formError.classList.remove("hidden");
      return;
    }
    if (!c || c.split(/\s+/).length < 5) {
      formError.textContent = "Veuillez saisir un contenu d'article d'au moins 5 mots.";
      formError.classList.remove("hidden");
      return;
    }

    const fd = new FormData();
    fd.append("title", t);
    fd.append("content", c);
    if (sourceEl.value.trim()) fd.append("source", sourceEl.value.trim());
    if (dateEl.value) fd.append("published_date", dateEl.value);
    fd.append("mode", modeEl.value);
    if (imageEl.files && imageEl.files[0]) {
      fd.append("image", imageEl.files[0]);
    }

    submitBtn.disabled = true;
    loadingBanner.classList.remove("hidden");

    try {
      const resp = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || data.error) {
        formError.textContent = data.detail || data.message || data.error || `Erreur HTTP ${resp.status}`;
        formError.classList.remove("hidden");
        return;
      }
      renderResult(data);
    } catch (err) {
      formError.textContent = `Erreur réseau ou réponse invalide: ${err.message}`;
      formError.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      loadingBanner.classList.add("hidden");
    }
  });

  checkHealth();
})();
