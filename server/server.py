import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so `from tools import ...` works from anywhere
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp < 2.0 fallback
    from mcp.server.fastmcp import FastMCP as MCPServer

from tools import tools_text, tools_image, tools_analysis, tools_similarity, tools_coherence
from tools.common import CORPUS_PATH, DATA_DIR, MUNICHUS_DIR
from tools import vision

mcp = MCPServer("arabic-news")

_index = None
_munichus_index = None


def _load_munichus_index() -> dict:
    """Lazily index MUNIChus article metadata from CSV (never loads images into memory)."""
    global _munichus_index
    if _munichus_index is not None:
        return _munichus_index
    _munichus_index = {}
    muni_env = os.environ.get("MUNICHUS_DIR", MUNICHUS_DIR).strip()
    if not muni_env:
        return _munichus_index
    muni_root = Path(muni_env)
    if not muni_root.exists():
        return _munichus_index
    csv_candidates = [
        muni_root / "MUNIChus_Arabic_Pilot_300_Annotated_Claude.csv",
        muni_root / "MUNIChus_Complete_Package" / "MUNIChus_Arabic_Pilot_300_Annotated_Claude.csv",
        muni_root / "articles.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.is_file()), None)
    if csv_path is None:
        return _munichus_index
    base_dir = csv_path.parent
    csv.field_size_limit(10**9)
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            aid = str(row.get("article_id") or row.get("id") or "").strip()
            if not aid:
                continue
            raw_paths = row.get("image_paths") or row.get("image_path") or ""
            img_rel = None
            if raw_paths.strip().startswith("["):
                try:
                    parsed = json.loads(raw_paths)
                    if isinstance(parsed, list) and parsed:
                        img_rel = str(parsed[0]).strip()
                except Exception:
                    img_rel = None
            elif raw_paths.strip():
                img_rel = raw_paths.strip()
            resolved_img = None
            if img_rel:
                for cand in (base_dir / "Visual_Gallery" / img_rel, base_dir / img_rel, muni_root / img_rel):
                    if cand.is_file():
                        resolved_img = str(cand.resolve())
                        break
            _munichus_index[aid] = {
                "id": aid,
                "title": row.get("title"),
                "text": row.get("content") or row.get("text") or row.get("text_raw"),
                "image_path": resolved_img or img_rel,
                "source": "MUNIChus",
                "date": row.get("date"),
            }
    return _munichus_index


@mcp.tool()
def ping() -> dict:
    """Health check. Call only to verify the server is alive.
    Takes no input, returns {"ok": true}. Never use it for article analysis."""
    return {"ok": True, "message": "pong"}


@mcp.tool()
def get_article(article_id: str) -> dict:
    """Fetch one news article from the corpus by id (e.g. 'sanad_000123').
    ALWAYS call this first. Returns title, text, source, date and image_path
    (null if the article has no image). On error returns
    {error, message, retryable}; do not retry when retryable is false."""
    
    global _index
    article_id = str(article_id).strip()
    if not article_id:
        return {"error": "invalid_input", "message": "article_id is empty.", "retryable": False}

    corpus_file = Path(os.environ.get("CORPUS_PATH", CORPUS_PATH))
    corpus_err = None
    if _index is None:
        try:
            with open(corpus_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            records = raw["articles"] if isinstance(raw, dict) else raw
            _index = {str(r["id"]): r for r in records}
        except FileNotFoundError:
            corpus_err = {"error": "corpus_not_found", "message": f"Missing {corpus_file}", "retryable": False}
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            corpus_err = {"error": "corpus_invalid", "message": str(e), "retryable": False}

    rec = _index.get(article_id) if _index is not None else None
    if rec is None:
        muni = _load_munichus_index()
        if article_id in muni:
            return dict(muni[article_id])
        if corpus_err is not None:
            return corpus_err
        return {"error": "article_not_found", "message": f"No article with id '{article_id}'.", "retryable": False}

    image = rec.get("image_path") or rec.get("image")
    # corpus stores paths relative to data/images/ (also accepts data/ or absolute)
    img = vision.resolve_image_path(image) if image else None
    return {
        "id": article_id,
        "title": rec.get("title"),
        "text": rec.get("text_raw") or rec.get("text"),
        "image_path": str(img.resolve()) if img else None,
        "source": rec.get("source"),
        "date": rec.get("date"),
    }


tools_text.register(mcp)
tools_image.register(mcp)
tools_analysis.register(mcp)
tools_similarity.register(mcp)
tools_coherence.register(mcp)


if __name__ == "__main__":
    mcp.run(transport="stdio")