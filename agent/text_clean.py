"""Clean the article ONCE, before any tool or LLM agent sees it.

Removes tashkeel (U+064B-U+065F, dagger alef U+0670) and tatweel (U+0640) only.
Letters are kept as written (hamza, ة, ى): the alef / ya / ta-marbuta unification is
done inside the server tools by normalize_arabic, exactly as during training.
"""
import re

_MARKS = re.compile(r"[ـً-ٰٟ]")


def strip_tashkeel_tatweel(text):
    """Return text without tashkeel and tatweel; non-strings are returned unchanged."""
    if not isinstance(text, str):
        return text
    return _MARKS.sub("", text)


def clean_article(article: dict) -> dict:
    """Copy of the article with title and text cleaned; originals kept under *_original."""
    out = dict(article)
    for key in ("title", "text"):
        value = out.get(key)
        cleaned = strip_tashkeel_tatweel(value)
        if cleaned != value:
            out[f"{key}_original"] = value
            out[key] = cleaned
    return out
