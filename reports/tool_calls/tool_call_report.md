# Taux d'appels d'outils corrects (groq/openai/gpt-oss-20b)

Un run est **correct** si les agents LLM ont appelé eux-mêmes tous les outils attendus, aucun outil en trop, sans répétition ni appel refusé, dans l'ordre texte → image → cohérence → fusion. Les outils attendus sont fixés avant l'exécution (`cases.csv`).

| Mode | n | Taux correct | Taux correct hors erreurs LLM | Précision des appels | Rappel des appels | Appels inutiles | Appels manquants | Runs interrompus (erreur LLM) | Latence moy. (ms) | p95 (ms) | Appels LLM moy. | Coût / article (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| multi | 30 | **0.9333** | 1.0 | 1.0 | 0.9722 | 0 | 2 | 2 | 14139.3 | 34310.7 | 5.0 | 0.001061 |
| single | 30 | **0.2** | 0.6667 | 1.0 | 0.2881 | 0 | 23 | 21 | 66407.8 | 145207.6 | 4.87 | 0.000729 |

## Par type de cas

| Mode | texte_et_image | texte_seul | image_seule | image_introuvable | image_non_appariee | injection |
|---|---:|---:|---:|---:|---:|---:|
| multi | 1.0 | 0.8 | 1.0 | 1.0 | 0.6667 | 1.0 |
| single | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |

## Runs incorrects (26)

* `multi` texte_seul_04 : manquants ['classify_text', 'analyze_text'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `multi` image_non_appariee_01 : manquants ['calculate_similarity'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_et_image_01 : manquants ['fuse_results'], en trop [], répétés [], ordre ok
* `single` texte_et_image_03 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok
* `single` texte_et_image_04 : manquants [], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_et_image_06 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok
* `single` texte_et_image_07 : manquants ['calculate_similarity'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_et_image_08 : manquants ['analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_et_image_09 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_et_image_10 : manquants ['analyze_text', 'analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_seul_01 : manquants ['classify_text', 'analyze_text', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_seul_02 : manquants ['analyze_text', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_seul_03 : manquants ['classify_text', 'analyze_text', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_seul_04 : manquants ['classify_text', 'analyze_text', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` texte_seul_05 : manquants ['analyze_text', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_seule_01 : manquants ['analyze_image', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_seule_02 : manquants ['analyze_image', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_seule_03 : manquants ['analyze_image', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_seule_04 : manquants ['analyze_image', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_seule_05 : manquants ['analyze_image', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_introuvable_01 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_introuvable_02 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_introuvable_03 : manquants ['analyze_text', 'analyze_image', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_non_appariee_01 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_non_appariee_02 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
* `single` image_non_appariee_03 : manquants ['classify_text', 'analyze_text', 'analyze_image', 'calculate_similarity', 'check_coherence', 'fuse_results'], en trop [], répétés [], ordre ok — interrompu par une erreur LLM (relancé à la prochaine exécution)
