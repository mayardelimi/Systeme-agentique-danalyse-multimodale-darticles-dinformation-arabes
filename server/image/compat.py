"""Table de compatibilité catégorie du texte <-> catégorie visuelle.

Règle de base : identité. Quelques paires voisines sont ajoutées, chacune avec
une justification (à reprendre dans le rapport). Tout le reste est incompatible.
"""
CATEGORIES = ["culture", "finance", "medical", "politics", "religion", "sports", "tech"]

# paires voisines (symétriques) et pourquoi
NEIGHBOUR_PAIRS = [
    ("finance", "politics"),   # politique économique : ministres, sommets, budgets
    ("finance", "tech"),       # économie numérique : entreprises, startups, bourse tech
    ("medical", "tech"),       # technologies médicales
    ("religion", "culture"),   # patrimoine, architecture et fêtes religieuses
]

COMPAT = {c: {c} for c in CATEGORIES}
for a, b in NEIGHBOUR_PAIRS:
    COMPAT[a].add(b)
    COMPAT[b].add(a)

ALIASES = {
    "sport": "sports", "sports": "sports",
    "economy": "finance", "economie": "finance", "économie": "finance", "finance": "finance",
    "technology": "tech", "technologie": "tech", "tech": "tech",
    "health": "medical", "medicine": "medical", "medical": "medical", "médecine": "medical",
    "politics": "politics", "politique": "politics",
    "religion": "religion", "culture": "culture",
    "generic": "generic", "générique": "generic",
}


def canonical(label) -> str | None:
    """Normalise un label (Sports, sport, économie...). None si inconnu."""
    if not isinstance(label, str):
        return None
    return ALIASES.get(label.strip().lower())


def is_compatible(text_cat: str, visual_cat: str) -> bool:
    return visual_cat in COMPAT.get(text_cat, set())
