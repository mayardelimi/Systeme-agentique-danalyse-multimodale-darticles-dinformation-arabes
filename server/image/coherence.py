"""check_coherence : table de compatibilité + score CLIP, règle de décision du sujet."""
import json
from pathlib import Path

import numpy as np

from . import clip_engine
from .compat import canonical, is_compatible
from .validate import ImageError, resolve_image

THRESHOLDS_PATH = Path(__file__).resolve().parent.parent / "models" / "coherence_thresholds.json"

# Valeurs PROVISOIRES, utilisées tant que scripts/calibrate_coherence.py n'a pas écrit
# le fichier JSON. Le cosinus ne se lit pas comme une probabilité : toujours calibrer.
DEFAULT_LO = 0.18
DEFAULT_HI = 0.26

# Sous cette confiance, la catégorie visuelle est trop incertaine pour déclarer « faible » à cause
# de la table seule (même valeur que le drapeau low_confidence d'analyze_image).
# Ajouté APRÈS le test final AMINA : à présenter comme tel dans le rapport, voir eval/.
MIN_VISUAL_CONF = 0.5


def load_thresholds() -> dict:
    """lo = null dans le JSON => la règle "CLIP trop bas" est désactivée (lo = -inf)."""
    try:
        with open(THRESHOLDS_PATH, encoding="utf-8") as f:
            d = json.load(f)
        lo = float("-inf") if d.get("lo") is None else float(d["lo"])
        return {"lo": lo, "hi": float(d["hi"]), "score_mode": d.get("score_mode", "raw"), "calibrated": True}
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
        return {"lo": DEFAULT_LO, "hi": DEFAULT_HI, "score_mode": "raw", "calibrated": False}


def compute_score(img_emb, txt_emb, mode: str = "raw") -> float:
    """raw : cosinus. z : cosinus normalisé par les similarités de l'image avec les prompts."""
    s = float(np.dot(img_emb, txt_emb))
    if mode == "z":
        mu, sd = clip_engine.baseline_stats(img_emb)
        return (s - mu) / (sd + 1e-6)
    return s


def decide(text_cat, visual_cat, clip_score, lo, hi, visual_conf=None, min_conf=MIN_VISUAL_CONF):
    """Règle du sujet, dans cet ordre. Renvoie (cohérence, règle).

    visual_conf (facultatif) = confiance de la catégorie visuelle donnée par analyze_image. Quand elle est
    connue et inférieure à min_conf, une incompatibilité de table ne suffit pas à alerter : « indéterminée ».
    Sans visual_conf, comportement inchangé."""
    if visual_cat == "generic":
        return "indéterminée", "generic_image"
    compatible = is_compatible(text_cat, visual_cat)
    if compatible and clip_score >= hi:
        return "élevée", "table_compatible_and_clip_high"
    if not compatible:
        if visual_conf is not None and visual_conf < min_conf:
            return "indéterminée", "table_incompatible_low_visual_confidence"
        return "faible", "table_incompatible"
    if clip_score < lo:
        return "faible", "clip_below_low_threshold"
    return "indéterminée", "intermediate"


def check(text_category, visual_category, summary_or_title, image_path, visual_confidence=None) -> dict:
    t_cat, v_cat = canonical(text_category), canonical(visual_category)
    if t_cat is None or t_cat == "generic":
        raise ImageError("invalid_input", f"unknown text_category '{text_category}'.")
    if v_cat is None:
        raise ImageError("invalid_input", f"unknown visual_category '{visual_category}'.")
    if not isinstance(summary_or_title, str) or not summary_or_title.strip():
        raise ImageError("invalid_input", "summary_or_title is empty; pass the title or summary.")
    if visual_confidence is not None:
        try:
            visual_confidence = float(visual_confidence)
        except (TypeError, ValueError):
            raise ImageError("invalid_input", "visual_confidence must be a number between 0 and 1 or null.")
        if not 0.0 <= visual_confidence <= 1.0:
            raise ImageError("invalid_input", "visual_confidence must be between 0 and 1.")

    path = resolve_image(image_path)
    th = load_thresholds()
    img = clip_engine.embed_image(str(path))
    txt = clip_engine.embed_texts([summary_or_title.strip()[:500]])[0]
    score = compute_score(img, txt, th["score_mode"])
    level, rule = decide(t_cat, v_cat, score, th["lo"], th["hi"], visual_confidence)
    shown = {**th, "lo": None if th["lo"] == float("-inf") else round(th["lo"], 4), "hi": round(th["hi"], 4)}
    return {
        "coherence": level,
        "alert": level == "faible",
        "clip_score": round(score, 4),
        "score_mode": th["score_mode"],
        "table_compatible": None if v_cat == "generic" else is_compatible(t_cat, v_cat),
        "rule": rule,
        "text_category": t_cat,
        "visual_category": v_cat,
        "visual_confidence": visual_confidence,
        "thresholds": shown,
    }
