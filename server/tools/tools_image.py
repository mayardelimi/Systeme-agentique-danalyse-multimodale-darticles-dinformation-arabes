from image.analyze import analyze
from image.coherence import check
from image.validate import ImageError


def _error(e: Exception) -> dict:
    if isinstance(e, ImageError):
        return {"error": e.code, "message": e.message, "retryable": e.retryable}
    return {"error": "model_unavailable",
            "message": f"image analysis failed ({type(e).__name__}).", "retryable": False}


def warmup():
    """Charge CLIP en arrière-plan : le premier appel d'outil ne paie plus le chargement
    (sinon la première latence fausse les mesures). N'écrit jamais sur stdout."""
    import threading

    def _run():
        try:
            from image import clip_engine, describe
            clip_engine._prompt_matrix()
            describe._concept_matrix()
        except Exception:
            pass  # le chargement paresseux reprendra à la première requête

    threading.Thread(target=_run, daemon=True).start()


def register(mcp):
    @mcp.tool()
    def analyze_image(image_path: str) -> dict:
        """Describe what a news photo shows and give its visual category
        (culture, finance, medical, politics, religion, sports, tech) or
        'generic' for portraits, logos, archive photos and documents.
        Pass the image_path returned by get_article. Do not call it for text,
        and do not call it when image_path is null. Returns visual_category,
        confidence, top3, is_generic, description_fr, description_ar.
        If low_confidence is true, say so and report top3. On error returns
        {error, message, retryable}; never invent image fields."""
        try:
            return analyze(image_path)
        except Exception as e:
            return _error(e)

    @mcp.tool()
    def check_coherence(text_category: str, visual_category: str,
                        summary_or_title: str, image_path: str,
                        visual_confidence: float | None = None) -> dict:
        """Decide whether an article's text and its image match. Call it ONLY
        after classify_text (text_category) and analyze_image (visual_category),
        and only when the article has an image. Pass the Arabic title or summary
        as summary_or_title. Also pass visual_confidence = the confidence returned by
        analyze_image (if it was below 0.5, an incompatible category gives
        'indéterminée' instead of 'faible'). Returns coherence ('élevée', 'faible' or
        'indéterminée'), alert (true when 'faible'), clip_score, table_compatible
        and the rule that decided. If alert is true, warn the user that text and
        image diverge instead of writing a reassuring summary. If
        thresholds.calibrated is false, mention that thresholds are provisional.
        Never change the returned values."""
        try:
            return check(text_category, visual_category, summary_or_title, image_path, visual_confidence)
        except Exception as e:
            return _error(e)
