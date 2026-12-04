"""MCP tool: calculate_similarity (multilingual CLIP, cosine similarity)."""
from tools import vision
from tools.common import ToolError, safe_tool

MAX_CHARS = 512   # CLIP text towers see ~77-128 tokens; longer text is truncated


def calculate_similarity_impl(text: str, image_path: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ToolError("invalid_input", "text is empty: give the article title or summary.")
    warnings, used = [], text.strip()
    if len(used) > MAX_CHARS:
        used, _ = used[:MAX_CHARS], warnings.append(f"text_truncated: only the first {MAX_CHARS} characters were used.")
    img = vision.load_image(image_path)
    v_img = vision.encode_image(img)                       # image encoder
    v_txt = vision.encode_text_multilingual([used])[0]     # Arabic-capable text encoder, same space
    sim = vision.cosine_similarity(v_txt, v_img)
    return {"similarite": round(sim, 4), "formule": "cosinus(A,B) = A.B / (||A|| ||B||)",
            "modele_image": vision.model_names()["image"],
            "modele_texte": vision.model_names()["texte_multilingue"],
            "nb_caracteres_texte": len(used), "warnings": warnings,
            "note": "Mesure l'alignement sémantique, pas la véracité de l'image ou de l'article."}


def register(mcp):
    @mcp.tool()
    @safe_tool
    def calculate_similarity(text: str, image_path: str) -> dict:
        """Cosine similarity (about -1..1; higher = closer) between an Arabic (or any
        language) title/summary and the article image in a shared multilingual CLIP
        space. Pass a SHORT text: the title or the summary, not the whole article.
        Returns {similarite, modele_image, modele_texte, ...}. It measures semantic
        alignment only, NOT whether the image or article is true. Errors use
        {error, message, retryable}; never invent a score when it fails."""
        return calculate_similarity_impl(text, image_path)
