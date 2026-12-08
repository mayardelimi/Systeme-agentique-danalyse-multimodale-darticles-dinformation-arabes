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


def injection_excerpts(*texts, width=40) -> list:
    """The suspicious passages themselves (with a little context, overlapping ones merged),
    to show a human what was detected."""
    out = []
    for t in texts:
        if not isinstance(t, str):
            continue
        spans = sorted((max(0, m.start() - width), min(len(t), m.end() + width))
                       for m in (rx.search(t) for rx in _RX) if m)
        merged = []
        for a, b in spans:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out += [("…" if a else "") + t[a:b].strip() + ("…" if b < len(t) else "") for a, b in merged]
    return list(dict.fromkeys(out))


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
