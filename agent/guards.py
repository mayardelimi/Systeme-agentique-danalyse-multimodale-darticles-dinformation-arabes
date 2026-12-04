"""Prompt-injection detection and synthesis guard (no LLM)."""
import re

_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (the )?(previous|above|system)",
    r"you are now\b", r"system prompt", r"reveal (your|the) (prompt|instructions|key)",
    r"call (the )?(tool|function)\b", r"do not (call|use) (any )?tools?",
    r"تجاهل (جميع |كل )?(التعليمات|الأوامر)", r"تجاهل ما سبق", r"أنت الآن",
]
_RX = [re.compile(p, re.I) for p in _PATTERNS]


def detect_injection(*texts) -> list:
    hits = []
    for t in texts:
        if isinstance(t, str):
            hits += [rx.pattern for rx in _RX if rx.search(t)]
    return sorted(set(hits))


def guard_synthesis(statut, candidate, image_description, fallback, max_chars=1200):
    """Accept an LLM synthesis only if it is safe; otherwise return the deterministic draft.
    Returns (text, source)."""
    c = (candidate or "").strip()
    if not c or len(c) > max_chars:
        return fallback, "modele_deterministe"
    if detect_injection(c):
        return fallback, "modele_deterministe (synthèse LLM rejetée : motif d'injection détecté)"
    if statut != "coherence_elevee" and image_description and image_description.strip().lower() in c.lower():
        return fallback, "modele_deterministe (synthèse LLM rejetée : s'appuie sur une image non cohérente)"
    return c, "llm"
