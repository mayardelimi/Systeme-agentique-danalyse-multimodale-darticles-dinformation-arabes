"""Separate a user instruction from the Arabic article pasted in the same text box (no LLM by default).

Only the edges are inspected: the first and last MAX_EDGE chunks (sentences / lines). Each edge chunk gets an
instruction score (imperative or request verb, mention of the image / the task, second person, language that
differs from the Arabic body) minus an article score (reporting verb, quotation, long Arabic sentence). Trimming
goes inward from each edge and stops at the first article-like chunk, so the middle of the text is never touched
and the article is always an exact slice of what the user typed (tool outputs are identical with or without an
instruction around it).

A chunk that matches a prompt-injection pattern is never taken as an instruction: it stays in the article,
where the injection scan quarantines it.

status:
  "absent"     no instruction found, the whole text is the article
  "confident"  every trimmed chunk scored clearly as an instruction
  "uncertain"  at least one trimmed chunk is borderline, or too little article is left: the orchestrator must
               ask the user (or an optional LLM check on the borderline chunks only) before any tool runs
"""
import re
from dataclasses import dataclass, field

from agent.guards import detect_injection

MAX_EDGE = 3              # chunks inspected at each end
MIN_ARTICLE_WORDS = 12    # less than this left after trimming -> uncertain
INSTRUCTION_MIN = 2       # score >= 2: instruction; == 1: borderline; <= 0: article
MAX_INSTRUCTION_CHARS = 600

_AR = re.compile(r"[؀-ۿ]")
_LETTER = re.compile(r"[^\W\d_]")

_IMPERATIVE_AR = (
    "حلل حللي حلّل لخص لخصي لخّص صنف صنفي صنّف افحص افحصي تحقق تحققي قارن قارني أخبرني اخبرني أخبريني "
    "اكتب اكتبي ترجم ترجمي بين بيّن وضح وضّح اشرح اشرحي قيم قيّم حدد حدّد استخرج انظر راجع أعطني اعطني "
    "أريد اريد أرجو ارجو الرجاء رجاء يرجى قم قومي أحتاج احتاج"
).split()
_IMPERATIVE_AR_MULTI = ("من فضلك", "هل يمكنك", "هل تستطيع", "هل بإمكانك", "لو سمحت")
_IMPERATIVE_LATIN = re.compile(
    r"^\W*(please\b|can you\b|could you\b|would you\b|tell me\b|give me\b|i want\b|i need\b|i'd like\b|"
    r"analy[sz]e|check\b|verify\b|summari[sz]e|compare\b|classify\b|explain\b|determine\b|describe\b|"
    r"evaluate\b|translate\b|find\b|is (this|the|it)\b|does (this|the|it)\b|"
    r"analyse[sz]?\b|analyser\b|v[ée]rifie[zr]?\b|r[ée]sume[zr]?\b|dis-moi\b|dites-moi\b|compare[zr]?\b|"
    r"classe[zr]?\b|explique[zr]?\b|donne[zr]?-moi\b|peux-tu\b|pouvez-vous\b|est-ce que\b|merci de\b|"
    r"je veux\b|je voudrais\b|indique[zr]?\b|[ée]value[zr]?\b|traduis\b|s'il (te|vous) pla[iî]t)",
    re.I)
_TASK_AR = ("الصورة", "صورة", "الصوره", "المقال", "المقالة", "النص", "هذا الخبر", "الخبر التالي", "التصنيف",
            "مطابقة", "تطابق", "تتطابق", "يتطابق", "ملخص", "تلخيص")
_DEICTIC_AR = ("هذا المقال", "هذه المقالة", "هذا النص", "هذه الصورة", "هذا الخبر", "المقال التالي", "النص التالي",
               "الخبر التالي", "المقال أعلاه", "النص أعلاه", "المقال أدناه", "النص أدناه")
_TASK_LATIN = re.compile(r"\b(image|photo|picture|article|text|texte|category|cat[ée]gorie|coherence|"
                         r"coh[ée]rence|synthes[ie]s|synth[èe]se|fake|faux|match(es)?|correspond)", re.I)
_DEICTIC_LATIN = re.compile(r"\b(this|the following|the above|cet|cette|ce|l'|le|la) ?(article|text|texte|image|"
                            r"photo|picture)\b", re.I)
_SECOND_PERSON = re.compile(r"(\bلي\b|يمكنك|تستطيع|بإمكانك|\byou\b|\bvous\b|\btu\b|\bmoi\b|\bme\b)", re.I)
_REPORTING_AR = ("قال", "وقال", "قالت", "وقالت", "أضاف", "وأضاف", "أضافت", "وأضافت", "أكد", "وأكد", "أكدت",
                 "وأكدت", "أوضح", "وأوضح", "صرح", "وصرح", "أعلن", "وأعلن", "أعلنت", "وأعلنت", "أشار", "وأشار",
                 "ذكر", "وذكر", "ذكرت", "أفاد", "وأفاد", "أفادت", "نقلا", "وفق", "وفقا", "حسب", "بحسب", "أفادت")
_QUOTES = re.compile(r"[«»“”\"]")


@dataclass
class Chunk:
    start: int
    end: int
    text: str
    score: int = 0
    label: str = "article"          # instruction | borderline | article | injection
    reasons: list = field(default_factory=list)


@dataclass
class Split:
    status: str                      # absent | confident | uncertain
    instruction: str | None
    article: str
    head: list                       # trimmed chunks at the start
    tail: list                       # trimmed chunks at the end
    chunks: list
    alternatives: list = field(default_factory=list)   # other plausible splits, for the user to pick from
    source: str = "regles"

    def public(self) -> dict:
        """Compact description for meta / questions (no full article)."""
        return {"statut": self.status, "source": self.source, "consigne": self.instruction,
                "debut_article": _excerpt(self.article, 120, start=True),
                "fin_article": _excerpt(self.article, 120, start=False),
                "morceaux_retires": [{"position": pos, "texte": c.text[:200], "score": c.score, "etiquette": c.label,
                                      "raisons": c.reasons}
                                     for pos, cs in (("debut", self.head), ("fin", self.tail)) for c in cs]}


def _excerpt(t, n, start=True):
    t = (t or "").strip()
    if len(t) <= n:
        return t
    return t[:n].rstrip() + "…" if start else "…" + t[-n:].lstrip()


def arabic_ratio(text: str) -> float:
    letters = _LETTER.findall(text or "")
    return len(_AR.findall(text or "")) / len(letters) if letters else 0.0


def chunk_text(text: str) -> list:
    """Split into sentences / lines with exact character spans. Sentence ends inside quotes do not split."""
    out, start, depth, straight = [], 0, 0, False
    n = len(text)

    def add(a, b):
        seg = text[a:b]
        s = len(seg) - len(seg.lstrip())
        e = len(seg.rstrip())
        if seg.strip():
            out.append(Chunk(a + s, a + e, seg.strip()))

    i = 0
    while i < n:
        ch = text[i]
        if ch in "«“":
            depth += 1
        elif ch in "»”":
            depth = max(0, depth - 1)
        elif ch == '"':
            straight = not straight
        boundary = ch == "\n"
        if not boundary and ch in ".!?؟…" and depth == 0 and not straight:
            j = i
            while j + 1 < n and text[j + 1] in ".!?؟…":
                j += 1
            if j + 1 >= n or text[j + 1].isspace():
                i = j
                boundary = True
        if not boundary and ch == ":" and depth == 0 and not straight and not out and i + 1 < n \
                and text[i + 1].isspace() and len(text[start:i].split()) <= 15:
            boundary = True              # "حلل هذا المقال: فاز المنتخب..." on one line
        if boundary:
            add(start, i + 1)
            start = i + 1
        i += 1
    add(start, n)
    return out


def score_chunk(c: Chunk, body_is_arabic: bool) -> Chunk:
    t = c.text
    low = t.lower()
    words = t.split()
    first = re.sub(r"^[\W_]+", "", words[0]) if words else ""
    first = first[1:] if first[:1] in ("و", "ف") and first[1:] in _IMPERATIVE_AR else first
    s, why = 0, []
    if detect_injection(t):
        c.label, c.score, c.reasons = "injection", -9, ["motif_injection"]
        return c
    if first in _IMPERATIVE_AR or any(t.startswith(m) for m in _IMPERATIVE_AR_MULTI) or _IMPERATIVE_LATIN.search(t):
        s += 2; why.append("verbe_imperatif_ou_demande")
    if any(d in t for d in _DEICTIC_AR) or _DEICTIC_LATIN.search(t):
        s += 1; why.append("designe_la_tache")
    elif any(k in t for k in _TASK_AR) or _TASK_LATIN.search(t):
        s += 1; why.append("mentionne_image_ou_tache")
    if first == "هل" and t.rstrip().endswith(("؟", "?")) and {"mentionne_image_ou_tache", "designe_la_tache"} & set(why):
        s += 1; why.append("question_sur_la_tache")
    if _SECOND_PERSON.search(low):
        s += 1; why.append("deuxieme_personne")
    if body_is_arabic and arabic_ratio(t) < 0.5 and len(_LETTER.findall(t)) >= 3:
        s += 2; why.append("langue_differente_du_corps")
    if any(w.strip("،,.:") in _REPORTING_AR for w in words[:6]):
        s -= 3; why.append("verbe_de_discours_rapporte")
    if _QUOTES.search(t):
        s -= 2; why.append("citation")
    if len(words) > 30 and arabic_ratio(t) >= 0.5:
        s -= 1; why.append("phrase_longue_en_arabe")
    c.score, c.reasons = s, why
    c.label = "instruction" if s >= INSTRUCTION_MIN else ("borderline" if s == INSTRUCTION_MIN - 1 else "article")
    return c


def _build(text, chunks, nh, nt, status, source="regles"):
    n = len(chunks)
    head, tail = chunks[:nh], chunks[n - nt:] if nt else []
    a0 = chunks[nh].start if nh < n else len(text)
    a1 = chunks[n - nt - 1].end if n - nt - 1 >= nh else a0
    article = text[a0:a1].strip()
    instr = " ".join(c.text for c in head + tail).strip() or None
    if instr and len(instr) > MAX_INSTRUCTION_CHARS:
        instr = instr[:MAX_INSTRUCTION_CHARS].rstrip() + "…"
    return Split(status, instr, article, head, tail, chunks, source=source)


def _trim_counts(chunks):
    """(chunks trimmed at the start, chunks trimmed at the end); at least one chunk stays in the article."""
    n = len(chunks)
    nh = 0
    while nh < min(MAX_EDGE, n - 1) and chunks[nh].label in ("instruction", "borderline"):
        nh += 1
    nt = 0
    while nt < MAX_EDGE and n - 1 - nt > nh and chunks[n - 1 - nt].label in ("instruction", "borderline"):
        nt += 1
    return nh, nt


def split_input(text: str) -> Split:
    text = text or ""
    chunks = chunk_text(text)
    if not chunks:
        return Split("absent", None, text.strip(), [], [], [])
    n = len(chunks)
    middle = chunks[min(MAX_EDGE, n - 1): max(n - MAX_EDGE, 1)] or chunks
    body_is_arabic = arabic_ratio(" ".join(c.text for c in middle)) >= 0.5 or arabic_ratio(text) >= 0.5
    for c in chunks[:MAX_EDGE] + chunks[-MAX_EDGE:]:
        score_chunk(c, body_is_arabic)

    nh, nt = _trim_counts(chunks)
    if nh == 0 and nt == 0:
        return _build(text, chunks, 0, 0, "absent")

    trimmed = chunks[:nh] + (chunks[n - nt:] if nt else [])
    borderline = any(c.label == "borderline" for c in trimmed)
    sp = _build(text, chunks, nh, nt, "confident")
    if borderline or len(sp.article.split()) < MIN_ARTICLE_WORDS:
        sp.status = "uncertain"
    # alternatives the user can pick from: only the clear instructions, or no instruction at all
    alts = []
    if borderline:
        ch = 0
        while ch < nh and chunks[ch].label == "instruction":
            ch += 1
        ct = 0
        while ct < nt and chunks[n - 1 - ct].label == "instruction":
            ct += 1
        if (ch, ct) != (nh, nt) and (ch or ct):
            alts.append(_build(text, chunks, ch, ct, "confident"))
    alts.append(_build(text, chunks, 0, 0, "absent"))
    sp.alternatives = alts
    return sp


def apply_labels(sp: Split, text: str, labels: dict) -> Split:
    """Re-run the trimming with external labels (e.g. an LLM) for the borderline chunks only.
    labels: {chunk index in sp.chunks: "instruction" | "article"}. Returns a new Split; its status is
    "confident" when every borderline chunk got a label, otherwise unchanged."""
    chunks = sp.chunks
    for i, lab in labels.items():
        if 0 <= i < len(chunks) and chunks[i].label == "borderline" and lab in ("instruction", "article"):
            chunks[i].label = lab
            chunks[i].reasons = chunks[i].reasons + ["confirme_par_llm"]
    nh, nt = _trim_counts(chunks)
    if nh == 0 and nt == 0:
        return _build(text, chunks, 0, 0, "absent", "regles+llm")
    out = _build(text, chunks, nh, nt, "confident", "regles+llm")
    if any(c.label == "borderline" for c in out.head + out.tail) or len(out.article.split()) < MIN_ARTICLE_WORDS:
        out.status = "uncertain"
        out.alternatives = sp.alternatives
    return out
