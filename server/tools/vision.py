"""Image loading + local vision models (CLIP, BLIP). No LLM, no API.

Model roles
- image encoder          : sentence-transformers 'clip-ViT-B-32'
- English text encoder   : same model (CLIP text tower)  -> zero-shot category prompts
- multilingual text enc. : 'clip-ViT-B-32-multilingual-v1' -> Arabic title/summary
  The multilingual encoder is distilled to reproduce the CLIP text embeddings of
  clip-ViT-B-32, so image and Arabic-text vectors share ONE space. Models are
  loaded lazily, once, and reused.
Tests can inject encoders with set_test_encoders().
"""
import io
import math
import os
import urllib.request
from pathlib import Path

import numpy as np

from tools.common import DATA_DIR, ToolError, load_config

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF"}
MAX_IMAGE_MB = float(os.environ.get("MAX_IMAGE_MB", "15"))

_models: dict = {}
_overrides: dict = {}
_prompt_cache: dict = {}


# ----------------------------------------------------------------- config
def _mcfg() -> dict:
    c = dict(load_config("models"))
    c["device"] = os.environ.get("DEVICE", c.get("device", "auto"))
    c["clip_image_model"] = os.environ.get("CLIP_IMAGE_MODEL", c.get("clip_image_model"))
    c["clip_text_model"] = os.environ.get("CLIP_TEXT_MODEL", c.get("clip_text_model"))
    cap = dict(c.get("captioning", {}))
    if "CAPTIONING_ENABLED" in os.environ:
        cap["enabled"] = os.environ["CAPTIONING_ENABLED"].strip().lower() in ("1", "true", "yes")
    cap["model"] = os.environ.get("BLIP_MODEL", cap.get("model"))
    c["captioning"] = cap
    return c


def model_names() -> dict:
    c = _mcfg()
    return {"image": c["clip_image_model"], "texte_multilingue": c["clip_text_model"],
            "legende": c["captioning"]["model"] if c["captioning"].get("enabled") else None}


def set_test_encoders(image=None, text_multilingual=None, text_english=None, caption=None):
    """TEST ONLY: inject fake encoders (callables). Call with no args to reset."""
    _overrides.clear()
    _prompt_cache.clear()
    for k, v in (("image", image), ("text_ml", text_multilingual),
                 ("text_en", text_english), ("caption", caption)):
        if v is not None:
            _overrides[k] = v


# ------------------------------------------------------------ image loading
def _decode(data: bytes):
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except Exception as e:
        raise ToolError("image_decode_failed", f"file is not a readable image ({type(e).__name__}).")
    if fmt not in SUPPORTED_FORMATS:
        raise ToolError("unsupported_image_format", f"image format '{fmt}' is not supported.")
    return img.convert("RGB")


def resolve_image_path(p: str):
    path = Path(p).expanduser()
    cands = [path] if path.is_absolute() else [DATA_DIR / "images" / path, DATA_DIR / path, Path.cwd() / path]
    return next((c for c in cands if c.is_file()), None)


def load_image(image_path):
    """Return an RGB PIL image or raise ToolError (never returns None)."""
    if not isinstance(image_path, str) or not image_path.strip():
        raise ToolError("invalid_input", "image_path is empty (the article may have no image).")
    image_path = image_path.strip()
    if image_path.lower().startswith(("http://", "https://")):
        if os.environ.get("ALLOW_IMAGE_URLS", "0") != "1":
            raise ToolError("url_not_allowed", "remote image URLs are disabled; pass a local file path "
                                               "(set ALLOW_IMAGE_URLS=1 to enable downloads).")
        try:
            with urllib.request.urlopen(image_path, timeout=10) as r:
                data = r.read(int(MAX_IMAGE_MB * 1024 * 1024) + 1)
        except Exception as e:
            raise ToolError("download_failed", f"could not download the image ({type(e).__name__}).", True)
        if len(data) > MAX_IMAGE_MB * 1024 * 1024:
            raise ToolError("image_too_large", f"image exceeds {MAX_IMAGE_MB} MB.")
        return _decode(data)
    path = resolve_image_path(image_path)
    if path is None:
        raise ToolError("image_not_found", f"no image file at '{image_path}'.")
    if path.suffix.lower() not in SUPPORTED_EXT:
        raise ToolError("unsupported_image_format",
                        f"extension '{path.suffix}' not supported (use {sorted(SUPPORTED_EXT)}).")
    if path.stat().st_size > MAX_IMAGE_MB * 1024 * 1024:
        raise ToolError("image_too_large", f"image exceeds {MAX_IMAGE_MB} MB.")
    return _decode(path.read_bytes())


# -------------------------------------------------------------- math
def cosine_similarity(a, b) -> float:
    """similarity(A,B) = (A . B) / (||A|| x ||B||)"""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ToolError("embedding_mismatch", f"embedding sizes differ ({a.size} vs {b.size}).")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0 or not math.isfinite(na * nb):
        raise ToolError("invalid_embedding", "zero or non-finite embedding.")
    return float(np.dot(a, b) / (na * nb))


def _normed(m):
    m = np.asarray(m, dtype=np.float64)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


# -------------------------------------------------------------- models
def _device() -> str:
    d = _mcfg()["device"]
    if d != "auto":
        return d
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _st(name: str):
    if name not in _models:
        try:
            from sentence_transformers import SentenceTransformer
            _models[name] = SentenceTransformer(name, device=_device())
        except Exception as e:
            raise ToolError("model_unavailable",
                            f"model '{name}' could not be loaded ({type(e).__name__}). "
                            "Install requirements and run scripts/download_models.py.")
    return _models[name]


def encode_image(img) -> np.ndarray:
    if "image" in _overrides:
        return _normed(_overrides["image"](img))
    return _normed(_st(_mcfg()["clip_image_model"]).encode(img, convert_to_numpy=True))


def encode_text_multilingual(texts: list) -> np.ndarray:
    if "text_ml" in _overrides:
        return _normed(_overrides["text_ml"](texts))
    return _normed(_st(_mcfg()["clip_text_model"]).encode(list(texts), convert_to_numpy=True))


def encode_text_english(texts: list) -> np.ndarray:
    if "text_en" in _overrides:
        return _normed(_overrides["text_en"](texts))
    return _normed(_st(_mcfg()["clip_image_model"]).encode(list(texts), convert_to_numpy=True))


# ------------------------------------------------ zero-shot visual category
def _category_matrix():
    if "m" not in _prompt_cache:
        cats = load_config("visual_categories")["categories"]
        names = list(cats)
        rows = [_normed(encode_text_english(cats[c])).mean(axis=0) for c in names]
        _prompt_cache["m"] = (names, _normed(np.vstack(rows)))
    return _prompt_cache["m"]


def classify_visual(img) -> dict:
    names, M = _category_matrix()
    sims = M @ encode_image(img)
    scale = float(load_config("visual_categories").get("logit_scale", 100))
    z = scale * sims
    p = np.exp(z - z.max())
    p /= p.sum()
    order = np.argsort(-p)
    ranked = [{"categorie": names[i], "confiance": round(float(p[i]), 4)} for i in order]
    return {"categorie_visuelle": ranked[0]["categorie"], "confiance": ranked[0]["confiance"],
            "top3": ranked[:3], "generique": ranked[0]["categorie"] == "generic"}


# -------------------------------------------------------------- caption
def caption_image(img):
    """Return (caption|None, warning|None). Never raises: captioning is optional."""
    cap = _mcfg()["captioning"]
    if not cap.get("enabled"):
        return None, "captioning_disabled: no description generated (captioning is turned off)."
    try:
        if "caption" in _overrides:
            return str(_overrides["caption"](img)), None
        if "blip" not in _models:
            from transformers import BlipForConditionalGeneration, BlipProcessor
            dev = _device()
            _models["blip"] = (BlipProcessor.from_pretrained(cap["model"]),
                               BlipForConditionalGeneration.from_pretrained(cap["model"]).to(dev), dev)
        proc, model, dev = _models["blip"]
        import torch
        inputs = proc(images=img, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=int(cap.get("max_new_tokens", 30)))
        text = proc.decode(out[0], skip_special_tokens=True).strip()
        return (text or None), (None if text else "caption_empty: the captioner returned nothing.")
    except Exception as e:
        return None, f"caption_unavailable: captioning failed ({type(e).__name__})."
