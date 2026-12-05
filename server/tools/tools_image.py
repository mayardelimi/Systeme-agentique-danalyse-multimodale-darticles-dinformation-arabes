"""MCP tools: analyze_image, classify_image (local models only, no LLM)."""
from tools import vision
from tools.common import safe_tool


def classify_image_impl(image_path: str) -> dict:
    img = vision.load_image(image_path)
    out = vision.classify_visual(img)
    from tools.common import load_config
    low = out["confiance"] < float(load_config("coherence").get("min_image_confidence", 0.4))
    out.update({"faible_confiance": low, "modele": vision.model_names()["image"],
                "methode": "zero-shot CLIP (prompts par catégorie)"})
    return out


def analyze_image_impl(image_path: str, with_caption: bool = True) -> dict:
    img = vision.load_image(image_path)
    out = vision.classify_visual(img)
    from tools.common import load_config
    out["faible_confiance"] = out["confiance"] < float(load_config("coherence").get("min_image_confidence", 0.4))
    warnings = []
    out.update({"description": None, "description_langue": None, "modele_categorie": vision.model_names()["image"],
                "modele_description": None})
    if with_caption:
        cap, w = vision.caption_image(img)
        if cap:
            out.update({"description": cap, "description_langue": "en",
                        "modele_description": vision.model_names()["legende"]})
        if w:
            warnings.append(w)
    else:
        warnings.append("caption_skipped: with_caption=false.")
    if out["generique"]:
        warnings.append("generic_image: portrait/logo/archive-like image; topic cannot be inferred reliably.")
    if out["faible_confiance"]:
        warnings.append("low_image_confidence: visual category is uncertain.")
    out["warnings"] = warnings
    return out


def register(mcp):
    @mcp.tool()
    @safe_tool
    def analyze_image(image_path: str, with_caption: bool = True) -> dict:
        """Analyze the image of an article with local models. Returns an automatic
        English caption ('description', null if captioning is off or failed), the
        visual category ('categorie_visuelle': sports|politics|finance|tech|medical|
        religion|culture|generic), its 'confiance' (0-1, softmax over categories),
        'top3', and 'generique' (true for portraits/logos/archive photos).
        image_path must be the local path returned by get_article (never a URL).
        Use for the image modality; do NOT use it to judge the text. On failure returns
        {error, message, retryable}: if error is image_not_found/unsupported_image_format,
        report the image as unusable and do not invent a description."""
        return analyze_image_impl(image_path, with_caption)

    @mcp.tool()
    @safe_tool
    def classify_image(image_path: str) -> dict:
        """Lightweight image classification only (no caption, faster): zero-shot CLIP
        visual category with confidence and top3. Same categories and error contract
        as analyze_image. Prefer analyze_image when a description is also needed."""
        return classify_image_impl(image_path)
