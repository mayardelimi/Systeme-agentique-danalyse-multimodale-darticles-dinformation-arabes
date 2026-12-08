"""MCP tools: check_coherence (decision rule) and fuse_results (final assembly).
Deterministic Python only. All thresholds/tables come from config/coherence.yaml."""
import math

from tools.common import ToolError, is_error, load_config, safe_tool

ELEVEE, FAIBLE, INDET = "coherence_elevee", "coherence_faible", "indeterminee"


def _fr(cfg, cat):
    return cfg.get("labels_fr", {}).get(cat, cat)


def compatibility(text_cat, visual_cat, cfg) -> str:
    if not text_cat or not visual_cat:
        return "non_evaluee"
    if visual_cat == "generic":
        return "non_evaluee"
    entry = cfg.get("compatibility", {}).get(text_cat)
    if entry is None:
        return "inconnue"
    if visual_cat in entry.get("compatible", []):
        return "compatible"
    if visual_cat in entry.get("partial", []):
        return "partielle"
    return "incompatible"


def decide(text_category, visual_category, similarity=None, text_confidence=None,
           image_confidence=None, has_image=True, cfg=None) -> dict:
    cfg = cfg or load_config("coherence")
    hi, lo = float(cfg["thresholds"]["high"]), float(cfg["thresholds"]["low"])
    prov = bool(cfg.get("provisional", True))
    min_t, min_i = float(cfg.get("min_text_confidence", 0.5)), float(cfg.get("min_image_confidence", 0.4))
    compat = compatibility(text_category, visual_category, cfg)
    suffix = " (seuils PROVISOIRES : à confirmer sur des paires vérifiées)" if prov else ""
    sim_txt = "non calculée" if similarity is None else f"{similarity:.3f}"
    alertes = []

    def out(statut, regle, expl):
        return {"statut": statut, "compatibilite_categories": compat, "similarite_clip": similarity,
                "regle": regle, "explication": expl + suffix, "alertes": alertes,
                "seuils": {"haut": hi, "bas": lo, "provisoire": prov}}

    if not has_image or not visual_category:
        alertes.append("Aucune image exploitable : cohérence texte-image non évaluée.")
        return out(INDET, "image_absente", "Aucune image exploitable ; aucune décision de cohérence n'est possible.")
    if not text_category:
        alertes.append("Catégorie du texte indisponible : cohérence texte-image non évaluée.")
        return out(INDET, "texte_indisponible", "La catégorie du texte est indisponible.")
    t, v = _fr(cfg, text_category), _fr(cfg, visual_category)
    if visual_category == "generic":
        return out(INDET, "image_generique",
                   f"L'image est générique (portrait, logo ou archive) : elle ne permet pas de confirmer "
                   f"ni d'infirmer le sujet « {t} » (similarité CLIP : {sim_txt}).")
    if (text_confidence is not None and text_confidence < min_t) or \
       (image_confidence is not None and image_confidence < min_i):
        alertes.append("Confiance insuffisante sur la catégorie du texte ou de l'image : décision réservée.")
        return out(INDET, "confiance_faible",
                   f"Catégorie du texte « {t} » (confiance {text_confidence}) ou de l'image « {v} » "
                   f"(confiance {image_confidence}) trop incertaine ; similarité CLIP : {sim_txt}.")
    msg_inc = (f"Incohérence texte-image : l'article relève de « {t} » alors que l'image relève de « {v} » "
               f"(similarité CLIP : {sim_txt}). L'image ne doit pas être utilisée comme preuve.")
    if similarity is None:
        if compat == "incompatible":
            alertes.append(msg_inc)
            return out(FAIBLE, "table_seule", f"Catégories incompatibles (« {t} » / « {v} ») ; score CLIP indisponible.")
        alertes.append("Score CLIP indisponible : cohérence ne peut pas être confirmée.")
        return out(INDET, "clip_indisponible", f"Catégories {compat} mais score CLIP indisponible.")
    if compat == "compatible" and similarity >= hi:
        return out(ELEVEE, "table_compatible_et_clip_haut",
                   f"Catégories compatibles (« {t} » / « {v} ») et similarité CLIP {similarity:.3f} ≥ {hi}.")
    if compat == "incompatible" or similarity < lo:
        alertes.append(msg_inc if compat == "incompatible" else
                       f"Similarité texte-image très faible ({similarity:.3f} < {lo}) : l'image ne correspond "
                       f"probablement pas à l'article. L'image ne doit pas être utilisée comme preuve.")
        if compat == "compatible" and similarity < lo:
            alertes.append("Signaux contradictoires : catégories compatibles mais similarité CLIP très faible.")
        return out(FAIBLE, "table_incompatible_ou_clip_bas",
                   f"Catégories {compat} (« {t} » / « {v} ») ; similarité CLIP {similarity:.3f} (seuil bas {lo}).")
    return out(INDET, "intermediaire",
               f"Cas intermédiaire : catégories {compat} (« {t} » / « {v} »), similarité CLIP {similarity:.3f} "
               f"entre {lo} et {hi}.")


# ----------------------------------------------------------------- fusion
def _synthese(cfg, statut, regle, cat, resume, desc, vis):
    parts = []
    if cat:
        parts.append(f"Article classé dans la catégorie « {_fr(cfg, cat)} ».")
        if resume:
            parts.append(f"Résumé : {resume}")
    else:
        parts.append("Le texte n'a pas pu être classé." + (f" Résumé : {resume}" if resume else ""))
    if regle == "image_absente":
        parts.append("Aucune image exploitable : synthèse fondée sur le texte seul.")
    elif statut == ELEVEE:
        d = f" (légende automatique en anglais : « {desc} »)" if desc else f" (catégorie visuelle « {_fr(cfg, vis)} »)"
        parts.append(f"L'image{d} est cohérente avec le contenu de l'article.")
    elif statut == FAIBLE:
        parts.append("Alerte : incohérence texte-image. Synthèse fondée sur le texte seul ; "
                     "l'image n'est pas utilisée et ne doit pas être utilisée comme preuve.")
    else:
        parts.append("La cohérence texte-image est indéterminée ; synthèse fondée sur le texte seul, "
                     "l'image n'est pas prise en compte.")
    return " ".join(parts)


def build_final(article, categorie_texte=None, analyse_texte=None, analyse_image=None, similarite=None,
                coherence=None, pretraitement=None, alertes=None, cfg=None) -> dict:
    cfg = cfg or load_config("coherence")
    al = list(alertes or [])
    art = article if isinstance(article, dict) else {}
    ok = lambda d: isinstance(d, dict) and not is_error(d)

    ct = None
    if ok(categorie_texte):
        ct = {"categorie": categorie_texte.get("category"), "confiance": categorie_texte.get("confidence"),
              "top3": categorie_texte.get("top3"), "faible_confiance": bool(categorie_texte.get("low_confidence"))}
        if ct["faible_confiance"]:
            al.append("Classification du texte peu fiable : la catégorie est incertaine.")
    elif is_error(categorie_texte):
        al.append(f"classification_texte_indisponible: {categorie_texte.get('message')}")

    at = {"mots_cles": [], "entites": None, "resume": None}
    if ok(analyse_texte):
        at["mots_cles"] = [k.get("term") if isinstance(k, dict) else k for k in analyse_texte.get("keywords") or []]
        ents = analyse_texte.get("entities")
        at["entites"] = None if ents is None else [
            {"texte": e.get("text"), "type": e.get("type") or e.get("label"), "occurrences": e.get("count", e.get("occurrences"))}
            if isinstance(e, dict) else {"texte": str(e), "type": None, "occurrences": None} for e in ents]
        if ents is None:
            al.append("Entités nommées non calculées (NER indisponible).")
        at["resume"] = analyse_texte.get("summary")
        al += [f"analyse_texte: {w}" for w in analyse_texte.get("warnings") or []]
    elif is_error(analyse_texte):
        al.append(f"analyse_texte_indisponible: {analyse_texte.get('message')}")

    ai = None
    if ok(analyse_image):
        ai = {"description": analyse_image.get("description"), "description_langue": analyse_image.get("description_langue"),
              "categorie_visuelle": analyse_image.get("categorie_visuelle"), "confiance": analyse_image.get("confiance"),
              "top3": analyse_image.get("top3"), "generique": analyse_image.get("generique"),
              "faible_confiance": analyse_image.get("faible_confiance")}
        al += [f"analyse_image: {w}" for w in analyse_image.get("warnings") or []]
    elif is_error(analyse_image):
        al.append(f"analyse_image_indisponible: {analyse_image.get('message')}")

    if not ok(coherence):
        coherence = decide(ct and ct["categorie"], ai and ai["categorie_visuelle"], similarite,
                           ct and ct["confiance"], ai and ai["confiance"], has_image=ai is not None, cfg=cfg)
    al += coherence.get("alertes", [])
    coh = {"similarite_clip": coherence.get("similarite_clip"), "compatibilite_categories": coherence["compatibilite_categories"],
           "statut": coherence["statut"], "explication": coherence["explication"], "regle": coherence.get("regle"),
           "seuils": coherence.get("seuils")}
    syn = _synthese(cfg, coh["statut"], coh["regle"], ct and ct["categorie"], at["resume"],
                    ai and ai["description"], ai and ai["categorie_visuelle"])
    seen, dedup = set(), []
    for a in al:
        if a not in seen:
            seen.add(a)
            dedup.append(a)
    return {"article": {"id": art.get("id"), "titre": art.get("title") or art.get("titre"), "source": art.get("source"),
                        "date": art.get("date"), "image_path": art.get("image_path")},
            "pretraitement": pretraitement if isinstance(pretraitement, dict) else None,
            "categorie_texte": ct, "analyse_texte": at, "analyse_image": ai, "coherence": coh,
            "synthese": syn, "alertes": dedup,
            "meta": {"synthese_source": "modele_deterministe",
                     "image_utilisable_pour_synthese": coh["statut"] == ELEVEE,
                     "seuils_provisoires": bool(cfg.get("provisional", True))}}


def register(mcp):
    @mcp.tool()
    @safe_tool
    def check_coherence(text_category: str | None = None, visual_category: str | None = None,
                        similarity: float | None = None, text_confidence: float | None = None,
                        image_confidence: float | None = None, text_for_similarity: str | None = None,
                        image_path: str | None = None) -> dict:
        """Decide text-image coherence with the project rule: (1) generic image or low
        confidence -> indeterminee; (2) compatible categories AND CLIP >= high threshold
        -> coherence_elevee; (3) incompatible categories OR CLIP < low threshold ->
        coherence_faible + alert; (4) otherwise indeterminee. Inputs must be the values
        returned by classify_text (category, confidence), analyze_image
        (categorie_visuelle, confiance) and calculate_similarity (similarite). If
        'similarity' is omitted but text_for_similarity and image_path are given, the
        CLIP score is computed here. Pass null for a missing image. Returns statut,
        compatibilite_categories, similarite_clip, explication, alertes, seuils."""
        for name, v in (("similarity", similarity), ("text_confidence", text_confidence), ("image_confidence", image_confidence)):
            if v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v)):
                raise ToolError("invalid_input", f"{name} must be a finite number or null.")
        if similarity is not None and not -1.0 <= similarity <= 1.0:
            raise ToolError("invalid_input", "similarity must be within [-1, 1].")
        cfg = load_config("coherence")
        known = set(cfg.get("labels_fr", {}))
        for name, v in (("text_category", text_category), ("visual_category", visual_category)):
            if v is not None and v not in known:
                raise ToolError("invalid_input", f"{name} '{v}' is unknown; expected one of {sorted(known)}.")
        warn = []
        if similarity is None and text_for_similarity and image_path and visual_category:
            from tools.tools_similarity import calculate_similarity_impl
            try:
                similarity = calculate_similarity_impl(text_for_similarity, image_path)["similarite"]
            except ToolError as e:
                warn.append(f"similarity_unavailable: {e.message}")
        res = decide(text_category, visual_category, similarity, text_confidence, image_confidence,
                     has_image=visual_category is not None, cfg=cfg)
        res["alertes"] += warn
        return res

    @mcp.tool()
    @safe_tool
    def fuse_results(article: dict, categorie_texte: dict | None = None, analyse_texte: dict | None = None,
                     analyse_image: dict | None = None, similarite: float | None = None,
                     coherence: dict | None = None, pretraitement: dict | None = None,
                     alertes: list[str] | None = None) -> dict:
        """Assemble the FINAL structured French JSON from the outputs of the other tools
        (classify_text, analyze_text, analyze_image, calculate_similarity, check_coherence).
        Call it LAST. It copies values (never invents them), computes the coherence if
        check_coherence was not called, collects all alerts, and writes a deterministic
        draft 'synthese' that relies on the image only when coherence is elevee. Tool
        outputs that failed may be passed as-is ({error,...}): they become alerts."""
        if not isinstance(article, dict):
            raise ToolError("invalid_input", "article must be an object.")
        return build_final(article, categorie_texte, analyse_texte, analyse_image, similarite,
                           coherence, pretraitement, alertes)
