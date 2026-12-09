"""Vérification déterministe des métadonnées d'un article (source, date, URL).

Aucun modèle : uniquement des règles. Le verdict ne dit PAS si l'article est
vrai ; il dit si ses métadonnées sont plausibles et cohérentes entre elles.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from urllib.parse import urlparse

# Domaines connus (corpus AMINA). À étendre si le corpus change.
KNOWN_SOURCES = {
    "elsharq": ["al-sharq.com", "alsharq.com"],
    "elrai": ["alrai.com", "elrai.com"],
    "youm7": ["youm7.com"],
}
MAX_AGE_YEARS = 15          # au-delà : date suspecte
FUTURE_TOLERANCE_DAYS = 1   # décalage de fuseau toléré
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
            "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d")
_YEAR_RE = re.compile(r"(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)")


def parse_date(value):
    """Retourne un `date` ou None. Accepte chiffres arabes-indiens et suffixe Z."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    s = value.strip().translate(_AR_DIGITS).replace("Z", "")
    s = re.sub(r"[+-]\d{2}:\d{2}$", "", s)
    s = re.sub(r"\.\d+$", "", s)
    for fmt in _FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _domain(url):
    try:
        p = urlparse(url)
    except Exception:
        return None, None
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return p.scheme, host or None


def _issue(code, severity, message):
    return {"code": code, "severity": severity, "message": message}


def verify(source=None, published_date=None, url=None, title=None, text=None,
           reference_date=None):
    ref = parse_date(reference_date) if reference_date else date.today()
    if ref is None:
        return {"status": "invalid_input", "error": "reference_date illisible"}
    issues = []

    # --- date ---
    d = None
    if published_date in (None, ""):
        issues.append(_issue("date_missing", "warning", "Date de publication absente."))
    else:
        d = parse_date(published_date)
        if d is None:
            issues.append(_issue("date_unparsable", "warning",
                                 f"Date illisible : {published_date!r}."))
        else:
            delta = (d - ref).days
            if delta > FUTURE_TOLERANCE_DAYS:
                issues.append(_issue("date_in_future", "error",
                                     f"Date postérieure à la date de référence ({d} > {ref})."))
            elif (ref - d).days > MAX_AGE_YEARS * 365:
                issues.append(_issue("date_too_old", "warning",
                                     f"Date antérieure à {MAX_AGE_YEARS} ans."))

    # --- source / url ---
    scheme = host = None
    if url:
        scheme, host = _domain(url)
        if scheme not in ("http", "https") or not host or "." not in host:
            issues.append(_issue("url_invalid", "error", f"URL invalide : {url!r}."))
            host = None
    if not source:
        issues.append(_issue("source_missing", "warning", "Source absente."))
    else:
        key = re.sub(r"[^a-z0-9]", "", str(source).lower())
        if key in KNOWN_SOURCES:
            if host and not any(host == dom or host.endswith("." + dom)
                                for dom in KNOWN_SOURCES[key]):
                issues.append(_issue("source_url_mismatch", "error",
                                     f"La source {source!r} ne correspond pas au domaine {host}."))
        else:
            issues.append(_issue("source_unknown", "info",
                                 f"Source {source!r} absente de la liste connue."))

    # --- cohérence date / contenu ---
    if d is not None:
        for label, content in (("titre", title), ("texte", text)):
            if not content:
                continue
            years = {int(y) for y in _YEAR_RE.findall(str(content).translate(_AR_DIGITS))}
            future = [y for y in years if y > ref.year]
            if future:
                issues.append(_issue("future_year_in_content", "warning",
                                     f"Le {label} cite une année future : {max(future)}."))
                break
        if title:
            years = {int(y) for y in _YEAR_RE.findall(str(title).translate(_AR_DIGITS))}
            if years and min(years) < d.year - 1 and max(years) < d.year - 1:
                issues.append(_issue("title_year_before_date", "info",
                                     f"Le titre cite {max(years)}, date de publication {d.year}."))

    errors = [i for i in issues if i["severity"] == "error"]
    warnings = [i for i in issues if i["severity"] == "warning"]
    if errors:
        verdict, rule = "suspecte", "error_found"
    elif warnings:
        verdict, rule = "indéterminée", "warning_found"
    elif d is None or not source:
        verdict, rule = "indéterminée", "insufficient_metadata"
    else:
        verdict, rule = "cohérente", "no_issue"
    return {"status": "ok", "verdict": verdict, "rule": rule, "issues": issues,
            "checked": {"date": str(d) if d else None, "domain": host,
                        "reference_date": str(ref)}}
