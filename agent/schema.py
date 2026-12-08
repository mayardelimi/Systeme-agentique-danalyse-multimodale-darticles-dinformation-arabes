"""Pydantic models for the final French JSON + validation helper."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Statut = Literal["coherence_elevee", "coherence_faible", "indeterminee"]


class _M(BaseModel):
    model_config = ConfigDict(extra="allow")


class Article(_M):
    id: Optional[str] = None
    titre: Optional[str] = None
    source: Optional[str] = None
    date: Optional[str] = None
    image_path: Optional[str] = None


class CategorieTexte(_M):
    categorie: str
    confiance: float = Field(ge=0, le=1)
    top3: Optional[list] = None
    faible_confiance: bool = False


class AnalyseTexte(_M):
    mots_cles: list = Field(default_factory=list)
    entites: Optional[list] = None          # null = NER not computed
    resume: Optional[str] = None


class AnalyseImage(_M):
    description: Optional[str] = None
    description_langue: Optional[str] = None
    categorie_visuelle: Optional[str] = None
    confiance: Optional[float] = Field(default=None, ge=0, le=1)
    top3: Optional[list] = None
    generique: Optional[bool] = None
    faible_confiance: Optional[bool] = None


class Coherence(_M):
    similarite_clip: Optional[float] = Field(default=None, ge=-1, le=1)
    compatibilite_categories: str
    statut: Statut
    explication: str


class ResultatAnalyse(_M):
    article: Article
    pretraitement: Optional[dict] = None
    categorie_texte: Optional[CategorieTexte] = None
    analyse_texte: AnalyseTexte
    analyse_image: Optional[AnalyseImage] = None
    coherence: Coherence
    synthese: str = Field(min_length=1)
    alertes: list[str] = Field(default_factory=list)
    meta: Optional[dict] = None


def validate_result(d: dict):
    """Return (ok: bool|None, errors: list[str]). ok is None if pydantic is missing.
    Each error is "<section>.<field>: <message>" so the caller can find the responsible tool."""
    try:
        ResultatAnalyse.model_validate(d)
    except ImportError:
        return None, ["pydantic_not_installed"]
    except ValidationError as e:
        return False, [f"{'.'.join(str(p) for p in err['loc']) or '<racine>'}: {err['msg']}"[:300]
                       for err in e.errors()]
    except Exception as e:
        return False, [f"<racine>: {str(e)[:300]}"]
    return True, []


def failing_sections(errors: list) -> set:
    """Top-level keys of the final JSON named in validate_result errors."""
    return {e.split(":", 1)[0].split(".", 1)[0] for e in errors}
