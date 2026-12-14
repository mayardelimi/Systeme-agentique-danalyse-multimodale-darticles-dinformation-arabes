# Miroir des Nouvelles · Multimodal agentic system for analyzing Arabic news articles

MCP server (deterministic tools + local models) and a multi-agent LLM client that analyse an Arabic news article (text + image + metadata): text classification, keywords / entities / summary, image category + caption, multilingual CLIP text-image similarity, coherence decision with alerts, and a final **French JSON**.

Design details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Image data: [`docs/IMAGE_DATASET.md`](docs/IMAGE_DATASET.md).

## Verification status (read this first)

| Item | Status |
|---|---|
| Coherence logic, image loading/errors, cosine, fusion, guards, tracing, agent workflow (multi / single / deterministic), calibration algorithm | **Executed** (67 unittest tests, 8 skipped, 0 failed) with **test doubles** for CLIP/BLIP/classifier/LLM |

## Outils sans LLM : image et métadonnées

Tous les outils ci-dessous sont déterministes ou utilisent un modèle local (CLIP). Aucun appel à un modèle génératif.

### Installation

```bash
pip install -r requirements.txt
```

Dépendances ajoutées : `mcp>=1.0,<2`, `opencv-python-headless>=4.10,<5`, `pandas`, `requests`, `huggingface_hub`.

### Outils

| Outil | Entrée | Sortie |
|---|---|---|
| `analyze_image` | `image_path` | catégorie visuelle (7), `generic`, confiance, `low_confidence` (< 0,5), description FR/AR |
| `check_coherence` | catégorie texte, catégorie image, titre/résumé, `image_path`, `visual_confidence` | `élevée` / `faible` / `indéterminée`, règle appliquée, alerte |
| `verify_metadata` | `source`, `date`, `url`, `title`, `text` | `cohérente` / `indéterminée` / `suspecte`, liste d'anomalies |

Seuils de cohérence : `server/models/coherence_thresholds.json` (lo = 0,4032, hi = 1,3165, score z). Ne pas les modifier après le test final.

### Règle de cohérence texte-image

`generic` → indéterminée ; catégories compatibles et score ≥ hi → élevée ; incompatibles → faible (sauf confiance visuelle < 0,5 → indéterminée) ; compatibles et score < lo → faible ; sinon indéterminée.

### Résultats mesurés (à citer avec leurs limites)

- Jeu de dev propre (71 images) : 100 %, optimiste, utilisé pour régler.
- Test de cohérence (147 paires) : fausses alertes 9,4 %.
- Paires difficiles (45, étiquetées par un seul juge) : AUC 0,81.
- Test final AMINA, une seule exécution : catégorie visuelle 79 % ; logos génériques 4/4, portraits 0/4 ; paires cohérentes publiées : 25 élevées, 4 faibles (12 %).
- La règle de faible confiance a été ajoutée après ce test ; son coût sur de vraies images incohérentes n'est pas mesuré.

### verify_metadata : règles

Date absente/illisible/future (> 1 jour)/de plus de 15 ans ; URL invalide ; source incohérente avec le domaine ; année future citée dans le titre ou le texte. Une anomalie « error » donne `suspecte`, un « warning » donne `indéterminée`. L'outil ne juge pas la véracité de l'article.

Évaluation : `python scripts/eval_metadata.py data/articles_meta.csv` (anomalies insérées, donc construites : le rappel montre que les règles marchent, pas qu'on détecte de vraies fraudes).

### Tests

```bash
python -m pytest tests -q
```
