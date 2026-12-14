"""Moteur CLIP local, sans LLM. Les modèles ne sont chargés qu'une fois.

Deux décisions séparées :
  1. la catégorie : softmax entre les 7 catégories seulement ;
  2. "generic" : softmax conjoint catégories + classes génériques, avec un
     biais (GENERIC_BIAS) soustrait aux logits génériques. Plus le biais est
     grand, plus il faut que l'image soit clairement générique.
     La valeur se choisit avec scripts/eval_zero_shot.py (balayage).
"""
import threading

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from .prompts import ALL_PROMPTS

IMG_MODEL = "clip-ViT-B-32"
TXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
TEMPERATURE = 100.0   # échelle logit de CLIP
GENERIC_BIAS = 1.0    # choisi par le balayage de eval_zero_shot.py ; à recalibrer sur le dev
GENERIC_THRESHOLD = 0.5

_lock = threading.RLock()  # le préchauffage et les appels peuvent se croiser
_img_model = None
_txt_model = None
_prompt_cache = None  # (classes, owners, matrice des prompts)


def _load():
    global _img_model, _txt_model
    with _lock:
        if _img_model is None:
            _img_model = SentenceTransformer(IMG_MODEL)
            _txt_model = SentenceTransformer(TXT_MODEL)


def embed_image(path: str) -> np.ndarray:
    _load()
    with Image.open(path) as im:
        im = im.convert("RGB")
        return _img_model.encode(im, normalize_embeddings=True)


def embed_texts(texts: list[str]) -> np.ndarray:
    _load()
    return _txt_model.encode(texts, normalize_embeddings=True)


def _prompt_matrix():
    global _prompt_cache
    with _lock:
        if _prompt_cache is None:
            owners, prompts = [], []
            for cls, plist in ALL_PROMPTS.items():
                for p in plist:
                    owners.append(cls)
                    prompts.append(p)
            _prompt_cache = (list(ALL_PROMPTS.keys()), owners, embed_texts(prompts))
        return _prompt_cache


def baseline_stats(img_emb: np.ndarray):
    """Moyenne et écart-type des similarités de l'image avec tous les prompts CLIP.
    Sert à normaliser le score image-titre (retire le biais propre à chaque image)."""
    _, _, mat = _prompt_matrix()
    sims = mat @ img_emb
    return float(sims.mean()), float(sims.std())


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def is_generic_class(c: str) -> bool:
    return c.startswith("generic:")


def class_logits(path: str, emb=None) -> dict:
    """Logit par classe (log-moyenne-exp sur les prompts de la classe).
    `emb` : embedding image déjà calculé (évite de ré-encoder l'image)."""
    img = embed_image(path) if emb is None else emb
    classes, owners, mat = _prompt_matrix()
    sims = mat @ img
    logits = {}
    for c in classes:
        idx = [i for i, o in enumerate(owners) if o == c]
        z = TEMPERATURE * sims[idx]
        # moyenne : une classe avec plus de prompts n'est pas avantagée
        logits[c] = float(z.max() + np.log(np.exp(z - z.max()).sum()) - np.log(len(idx)))
    return logits


def decide(logits: dict, generic_bias: float = GENERIC_BIAS,
           threshold: float = GENERIC_THRESHOLD) -> dict:
    """Transforme les logits en décision (fonction pure, testable sans modèle)."""
    cats = [c for c in logits if not is_generic_class(c)]
    gens = [c for c in logits if is_generic_class(c)]

    cat_p = _softmax(np.array([logits[c] for c in cats]))
    ranked = sorted(zip(cats, cat_p), key=lambda x: -x[1])

    joint_names = cats + gens
    joint = np.array([logits[c] - (generic_bias if is_generic_class(c) else 0.0)
                      for c in joint_names])
    joint_p = _softmax(joint)
    gen_p = {c: float(joint_p[i]) for i, c in enumerate(joint_names) if is_generic_class(c)}
    generic_prob = sum(gen_p.values())
    reason = max(gen_p, key=gen_p.get).split(":")[1] if gens else None
    flagged = generic_prob > threshold

    return {
        "category": ranked[0][0],
        "confidence": float(ranked[0][1]),
        "top3": [(c, float(p)) for c, p in ranked[:3]],
        "is_generic": bool(flagged),
        "generic_prob": float(generic_prob),
        "generic_reason": reason if flagged else None,
    }


def classify_image(path: str, generic_bias: float = GENERIC_BIAS, emb=None,
                   threshold: float = GENERIC_THRESHOLD) -> dict:
    logits = class_logits(path, emb)
    out = decide(logits, generic_bias, threshold)
    out["logits"] = logits
    return out
