# Justification des seuils de cohérence (courbes précision/rappel, DEV)

Données : `pair_scores.csv`, scores CLIP réels. DEV : 70 paires, dont 58 non génériques utilisées pour les courbes (28 cohérentes, 30 incohérentes). TEST : 70 paires, utilisées une seule fois après le choix des seuils.

## Règle de choix

* **Seuil bas** (alerte, similarité < bas) : meilleure précision parmi les seuils de rappel ≥ 0.9. On privilégie le rappel, car manquer une incohérence est l'erreur la plus grave.
* **Seuil haut** (élevée, similarité ≥ haut) : meilleur rappel parmi les seuils de précision ≥ 0.95. On n'affirme une cohérence élevée que si l'on en est presque sûr.
* Entre les deux seuils, la règle répond « indéterminée ».

## Seuils retenus

| Seuil | Valeur | Précision (DEV) | Rappel (DEV) |
|---|---:|---:|---:|
| bas | **0.2324** | 0.9032 | 0.9333 |
| haut | **0.2394** | 0.9524 | 0.7143 |

![courbes](threshold_justification.png)

## Règle complète (table + seuils + image générique + confiance), DEV puis TEST

| Seuils (bas / haut) | Split | Alerte P | Alerte R | Élevée P | Élevée R | Indéterminée |
|---|---|---:|---:|---:|---:|---:|
| provisoire (config actuelle) | dev | 0.6061 | 0.5714 | 1.0 | 0.1143 | 0.4714 |
| provisoire (config actuelle) | test | 0.6875 | 0.6286 | 0.875 | 0.2 | 0.4286 |
| 0,22 / 0,22 (proposition phase 3) | dev | 0.6111 | 0.6286 | 0.875 | 0.2 | 0.3714 |
| 0,22 / 0,22 (proposition phase 3) | test | 0.6316 | 0.6857 | 0.75 | 0.2571 | 0.2857 |
| 0.2324 / 0.2394 (courbe P/R, choisi) | dev | 0.6216 | 0.6571 | 1.0 | 0.1714 | 0.3857 |
| 0.2324 / 0.2394 (courbe P/R, choisi) | test | 0.619 | 0.7429 | 0.875 | 0.2 | 0.2857 |

Pourquoi pas 0,22 / 0,22 : avec un seuil bas égal au seuil haut, la zone intermédiaire disparaît, donc la 4e règle de l'énoncé (« cas intermédiaire → indéterminée ») ne s'applique plus jamais au score.

## Limites

* Les paires « cohérentes » sont les paires originales de MUNIChus, supposées cohérentes mais **non vérifiées par un humain** ; les paires « incohérentes » sont construites (image d'une autre catégorie).
* only 28 coherent / 30 incoherent pairs: fewer than 30 per class, thresholds are unreliable (keep them marked provisional).
