"""analyze_image : CLIP zero-shot + règles de vision classique. Aucun LLM."""
import json
from pathlib import Path

from . import clip_engine, describe, vision
from .validate import resolve_image

PARAMS_PATH = Path(__file__).resolve().parent.parent / "models" / "generic_params.json"

# Seuils des règles « generic » : valeurs par défaut, remplacées par
# server/models/generic_params.json (écrit par scripts/calibrate_generic.py).
# Une valeur null dans le JSON désactive la règle correspondante.
FACE_RATIO = 0.12   # plus grand visage / surface image => portrait
BW_SATURATION = 0.06  # saturation moyenne sous ce seuil => noir et blanc => archive
FLAT_RATIO = 0.65   # part de la couleur dominante au-dessus => logo / graphique
DEFAULT_PARAMS = {
    "bias": clip_engine.GENERIC_BIAS, "clip_threshold": clip_engine.GENERIC_THRESHOLD,
    "face_ratio": FACE_RATIO, "flat_ratio": FLAT_RATIO, "bw_saturation": BW_SATURATION,
}
_params = None


def params() -> dict:
    global _params
    if _params is None:
        _params = dict(DEFAULT_PARAMS)
        try:
            with open(PARAMS_PATH, encoding="utf-8") as f:
                saved = json.load(f)
            _params.update({k: saved[k] for k in DEFAULT_PARAMS if k in saved})
            _params["calibrated"] = True
        except (FileNotFoundError, ValueError):
            _params["calibrated"] = False
    return _params

LOW_CONFIDENCE = 0.5
MIN_SIDE = 150
MIN_BLUR = 50.0


# Description d'une image générique : on nomme le type d'image, pas des "concepts"
GENERIC_DESC = {
    "portrait": ("un portrait", "صورة شخصية"),
    "logo": ("un logo ou un graphique", "شعار أو رسم"),
    "archive": ("une photo d'archive", "صورة أرشيفية"),
    "document": ("un document ou un graphique", "وثيقة أو رسم بياني"),
}


def generic_decision(clip: dict, f: dict, p: dict | None = None):
    """Renvoie (is_generic, raison, source). L'ordre compte : règles fiables d'abord."""
    p = p or params()
    face = f["largest_face_ratio"]
    if p["face_ratio"] is not None and face is not None and face >= p["face_ratio"]:
        return True, "portrait", "face_detector"
    if p["flat_ratio"] is not None and f["flat_ratio"] >= p["flat_ratio"]:
        return True, "logo", "flat_background"
    if p["bw_saturation"] is not None and f["mean_saturation"] < p["bw_saturation"]:
        return True, "archive", "grayscale"
    if clip["is_generic"]:
        return True, clip["generic_reason"], "clip"
    return False, None, None


def analyze(image_path: str) -> dict:
    path = resolve_image(image_path)  # peut lever ImageError
    emb = clip_engine.embed_image(str(path))
    p = params()
    clip = clip_engine.classify_image(str(path), generic_bias=p["bias"], emb=emb,
                                      threshold=p["clip_threshold"])
    f = vision.features(path)
    is_generic, reason, source = generic_decision(clip, f, p)
    desc = describe.concepts(emb)
    if is_generic and reason in GENERIC_DESC:
        fr, ar = GENERIC_DESC[reason]
        desc["description_fr"] = f"Image générique : {fr}."
        desc["description_ar"] = f"صورة عامة: {ar}."

    low_quality = min(f["width"], f["height"]) < MIN_SIDE or (f["blur"] is not None and f["blur"] < MIN_BLUR)
    return {
        "visual_category": "generic" if is_generic else clip["category"],
        "best_category": clip["category"],
        "confidence": round(clip["confidence"], 4),
        "top3": [{"category": c, "confidence": round(p, 4)} for c, p in clip["top3"]],
        "low_confidence": bool(clip["confidence"] < LOW_CONFIDENCE),
        "is_generic": is_generic,
        "generic_reason": reason,
        "generic_source": source,
        "generic_prob_clip": round(clip["generic_prob"], 4),
        "description_fr": desc["description_fr"],
        "description_ar": desc["description_ar"],
        "concepts": desc["concepts"],
        "n_faces": f["n_faces"],
        "quality": {"width": f["width"], "height": f["height"], "blur": f["blur"], "low_quality": bool(low_quality)},
        "model": "clip-ViT-B-32 zero-shot + rules",
    }
