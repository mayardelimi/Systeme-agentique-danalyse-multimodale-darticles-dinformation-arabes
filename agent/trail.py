"""Decision trail: verdict first, then which tools ran and why, scores, alerts, guard vetoes, short synthesis."""
import re

VERDICT_LABEL = {
    "coherence_elevee": "Texte et image cohérents",
    "coherence_faible": "Texte et image incohérents : l'image ne doit pas servir de preuve",
    "indeterminee": "Cohérence indéterminée",
}

WHY = {
    "preprocess_text": "normaliser le texte arabe avant l'analyse",
    "classify_text": "un texte est fourni : déterminer sa catégorie",
    "analyze_text": "un texte est fourni : mots-clés, entités et résumé",
    "analyze_image": "une image est fournie : description et catégorie visuelle",
    "calculate_similarity": "texte et image présents : mesurer la similarité CLIP",
    "check_coherence": "texte et image présents : appliquer les règles de cohérence",
    "fuse_results": "assembler le résultat final à partir des sorties d'outils",
    "get_article": "charger l'article demandé",
}


def _first_sentences(text, max_chars=300):
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    parts = re.split(r"(?<=[.!?])\s+", t)
    out = ""
    for p in parts:
        if len(out) + len(p) + 1 > max_chars:
            break
        out = (out + " " + p).strip()
    return out or t[:max_chars].rstrip() + "…"


def guard_vetoes(run, final):
    meta = final.get("meta") or {}
    out = []
    src = meta.get("synthese_source") or ""
    if src.startswith("modele_deterministe") and run.llm_synthese:
        out.append({"garde": "guard_synthesis", "decision": "synthèse LLM rejetée", "detail": src})
    if run.quarantine:
        out.append({"garde": "detect_injection", "decision": "article en quarantaine : aucun appel LLM",
                    "detail": "motif d'injection de prompt dans l'article"})
    for r in run.rejected:
        out.append({"garde": "orchestrateur", "decision": f"appel refusé : {r.get('outil')}",
                    "detail": f"{r.get('agent')} : {r.get('erreur')}"})
    if "injection_prompt_image" in run.review_reasons:
        out.append({"garde": "detect_injection", "decision": "description d'image ignorée pour la synthèse",
                    "detail": "motif d'injection dans la légende"})
    for rep in meta.get("reparations_schema") or []:
        out.append({"garde": "validate_result", "decision": f"section renvoyée à {', '.join(rep.get('outils') or [])}",
                    "detail": "; ".join(rep.get("erreurs") or [])[:200]})
    return out


def decision_trail(run, final) -> dict:
    coh = final.get("coherence") or {}
    ct = final.get("categorie_texte") or {}
    ai = final.get("analyse_image") or {}
    meta = final.get("meta") or {}
    statut = coh.get("statut")
    outils = []
    for e in run.tool_log:
        res = e["resultat"]
        outils.append({"outil": e["outil"], "par": e["agent"], "choisi_par_llm": e["par_llm"],
                       "raison": WHY.get(e["outil"], ""),
                       "statut": "ok" if not (isinstance(res, dict) and "error" in res) else res.get("error")})
    return {
        "verdict": {"statut": statut, "libelle": VERDICT_LABEL.get(statut, statut),
                    "categorie_texte": ct.get("categorie"), "categorie_visuelle": ai.get("categorie_visuelle"),
                    "revue_humaine_requise": meta.get("revue_humaine_requise", False)},
        "consigne": run.instruction_meta,
        "langue_article": run.language,
        "outils": outils,
        "scores": {"confiance_texte": ct.get("confiance"), "confiance_image": ai.get("confiance"),
                   "similarite_clip": coh.get("similarite_clip")},
        "alertes": final.get("alertes") or [],
        "vetos_garde": guard_vetoes(run, final),
        "synthese_courte": _first_sentences(final.get("synthese")),
    }
