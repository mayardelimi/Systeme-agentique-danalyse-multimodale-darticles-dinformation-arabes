"""Description sans LLM : récupération dans une banque de concepts FR/AR.

Chaque concept = (prompt anglais pour CLIP, texte français, texte arabe).
Vocabulaire fermé : c'est une limite à signaler dans le rapport.
"""
import threading

import numpy as np

from .clip_engine import TEMPERATURE, embed_texts

CONCEPTS = [
    # sports
    ("football players on a pitch", "des joueurs de football", "لاعبو كرة قدم"),
    ("a stadium with spectators", "un stade avec des spectateurs", "ملعب مع جمهور"),
    ("an athlete running", "un athlète en course", "رياضي يركض"),
    ("basketball players", "des joueurs de basket-ball", "لاعبو كرة سلة"),
    ("a tennis player", "un joueur de tennis", "لاعب تنس"),
    # finance
    ("banknotes and coins", "des billets et des pièces", "أوراق نقدية وعملات"),
    ("a stock market screen with charts", "un écran de bourse avec des graphiques", "شاشة بورصة برسوم بيانية"),
    ("a business meeting", "une réunion d'affaires", "اجتماع عمل"),
    ("skyscrapers in a financial district", "des gratte-ciel d'un quartier d'affaires", "ناطحات سحاب في حي مالي"),
    ("an oil industry facility", "une installation pétrolière", "منشأة نفطية"),
    # médical
    ("a doctor with a patient", "un médecin avec un patient", "طبيب مع مريض"),
    ("a hospital", "un hôpital", "مستشفى"),
    ("medical equipment and syringes", "du matériel médical", "معدات طبية"),
    ("a laboratory with a microscope", "un laboratoire", "مختبر"),
    ("a surgery in an operating room", "une opération chirurgicale", "عملية جراحية"),
    # politique
    ("politicians at a podium", "des responsables politiques à une tribune", "سياسيون على منصة"),
    ("a parliament session", "une séance parlementaire", "جلسة برلمانية"),
    ("national flags", "des drapeaux nationaux", "أعلام وطنية"),
    ("two leaders shaking hands", "une poignée de main entre dirigeants", "مصافحة بين قادة"),
    ("a crowd of protesters", "une foule de manifestants", "حشد من المتظاهرين"),
    ("soldiers", "des soldats", "جنود"),
    # religion
    ("worshippers praying in a mosque", "des fidèles en prière dans une mosquée", "مصلون في مسجد"),
    ("a mosque with a minaret", "une mosquée avec un minaret", "مسجد بمئذنة"),
    ("the Quran", "un Coran", "مصحف"),
    ("pilgrims around the Kaaba", "des pèlerins autour de la Kaaba", "حجاج حول الكعبة"),
    # culture
    ("an art exhibition in a museum", "une exposition d'art", "معرض فني"),
    ("a concert with musicians", "un concert", "حفل موسيقي"),
    ("a theatre stage with actors", "une scène de théâtre", "مسرح"),
    ("a historical monument", "un monument historique", "معلم تاريخي"),
    ("a library with books", "une bibliothèque", "مكتبة"),
    # tech
    ("a smartphone", "un smartphone", "هاتف ذكي"),
    ("a laptop computer", "un ordinateur portable", "حاسوب محمول"),
    ("a robot", "un robot", "روبوت"),
    ("an electronic circuit board", "un circuit électronique", "دارة إلكترونية"),
    ("servers in a data center", "des serveurs dans un centre de données", "خوادم في مركز بيانات"),
    # divers
    ("a crowd of people", "une foule", "حشد من الناس"),
    ("a city street", "une rue de ville", "شارع في مدينة"),
    ("a landscape", "un paysage", "منظر طبيعي"),
]

MIN_PROB = 0.15   # un concept secondaire doit dépasser ce seuil
MAX_CONCEPTS = 2

_emb = None
_lock = threading.Lock()


def _concept_matrix():
    global _emb
    with _lock:
        if _emb is None:
            _emb = embed_texts([f"a photo of {en}" for en, _, _ in CONCEPTS])
        return _emb


def concepts(img_emb: np.ndarray) -> dict:
    sims = _concept_matrix() @ img_emb
    z = TEMPERATURE * sims
    p = np.exp(z - z.max())
    p /= p.sum()
    order = np.argsort(-p)
    chosen = [i for k, i in enumerate(order[:MAX_CONCEPTS]) if k == 0 or p[i] >= MIN_PROB]
    items = [{"fr": CONCEPTS[i][1], "ar": CONCEPTS[i][2], "score": round(float(p[i]), 3)} for i in chosen]
    return {
        "concepts": items,
        "description_fr": "Image montrant : " + " ; ".join(c["fr"] for c in items) + ".",
        "description_ar": "صورة تُظهر: " + "؛ ".join(c["ar"] for c in items) + ".",
    }
