# Schémas du système

Trois schémas tirés du code actuel (`agent/agent.py`, `agent/guards.py`, `server/server.py`,
`server/tools/*.py`, `web/app.py`). Ils s'affichent directement sur GitHub. Pour les exporter en PNG :
`npx -y @mermaid-js/mermaid-cli -i docs/diagrams.md -o docs/diagrams.png`.

---

## 1. Architecture globale

```mermaid
flowchart LR
    %% ---------- Entrées ----------
    subgraph IN["Entrées"]
        U1["Interface web<br/>FastAPI · web/app.py"]
        U2["Ligne de commande<br/>agent/client.py"]
        D1[("Article : id, ou titre + texte arabe<br/>+ image facultative")]
        HU(("Utilisateur<br/>répond aux questions<br/>de l'agent"))
    end

    %% ---------- Client agentique ----------
    subgraph AG["Client agentique · agent/"]
        OR["Orchestrateur Python, sans LLM<br/>analyze_article()<br/>routage · liaison des arguments · ensure()"]
        GD["Garde-fous<br/>detect_injection · guard_synthesis<br/>validation Pydantic · repli déterministe"]
        subgraph LLMS["3 agents LLM spécialisés, appelés l'un après l'autre"]
            AT["Agent 1 · TEXTE<br/>prompt text_agent<br/>outils : classify_text, analyze_text"]
            AI["Agent 2 · IMAGE<br/>prompt image_agent<br/>outils : analyze_image, calculate_similarity"]
            AF["Agent 3 · FUSION<br/>prompt fusion_agent<br/>outils : check_coherence, fuse_results<br/>+ rédaction de la synthèse"]
        end
        LM(["Modèle LLM partagé via LiteLLM<br/>config.yaml : model"])
        TB["Client MCP · toolbox.py"]
        TR[("Trace JSONL<br/>eval/trace.jsonl")]
    end

    %% ---------- Serveur MCP ----------
    subgraph SV["Serveur MCP · server/server.py · stdio · aucun LLM"]
        T0["get_article · ping"]
        T1["preprocess_text<br/>classify_text<br/>analyze_text"]
        T2["analyze_image · classify_image<br/>calculate_similarity"]
        T3["check_coherence<br/>fuse_results"]
    end

    %% ---------- Modèles et données ----------
    subgraph MD["Modèles locaux et données"]
        M1["TF-IDF + LinearSVC<br/>7 catégories SANAD"]
        M2["IDF mots-clés · TextRank<br/>NER CAMeL, facultatif"]
        M3["CLIP ViT-B/32<br/>+ encodeur texte CLIP multilingue"]
        M4["BLIP · légende en anglais"]
        C1[("coherence.yaml<br/>seuils + table de compatibilité")]
        C2[("corpus.json SANAD · MUNIChus<br/>data/images/")]
    end

    OUT[["JSON final en français<br/>catégories, entités, image, cohérence,<br/>synthèse, alertes, meta"]]

    U1 --> OR
    U2 --> OR
    OR <-. "ask_human : question ⇄ réponse<br/>quarantaine · catégorie incertaine" .-> HU
    HU --- U1
    HU --- U2
    D1 -.-> U1
    D1 -.-> U2
    OR -- "1" --> AT
    OR -- "2" --> AI
    OR -- "3" --> AF
    AT -.- LM
    AI -.- LM
    AF -.- LM
    OR --- GD
    AT -- "tool_calls" --> TB
    AI -- "tool_calls" --> TB
    AF -- "tool_calls" --> TB
    OR -- "appels directs" --> TB
    TB <== "MCP JSON-RPC stdio" ==> SV
    T0 --- C2
    T1 --- M1
    T1 --- M2
    T2 --- M3
    T2 --- M4
    T3 --- C1
    OR --> OUT
    OR -.-> TR

    classDef entree fill:#e8f1fb,stroke:#3b6ea5,color:#1b2a3a
    classDef orch fill:#fff4dc,stroke:#b8860b,color:#3a2c00
    classDef llm fill:#f1e8fb,stroke:#7a4fb5,color:#2b1a40
    classDef garde fill:#fde8e8,stroke:#b54a4a,color:#3f1515
    classDef outil fill:#e6f5ea,stroke:#3c8c55,color:#123a1f
    classDef modele fill:#eeeeee,stroke:#777,color:#222
    classDef sortie fill:#dff3f3,stroke:#2d8a8a,color:#0f3333
    classDef humain fill:#ffe9d6,stroke:#d9822b,color:#3d2000
    class U1,U2,D1 entree
    class OR,TB orch
    class AT,AI,AF,LM llm
    class GD garde
    class T0,T1,T2,T3 outil
    class M1,M2,M3,M4,C1,C2 modele
    class OUT,TR sortie
    class HU humain
```

### Légende

| Couleur | Type de composant | Rôle |
|---|---|---|
| Bleu | **Entrées** | Interface web ou ligne de commande. Reçoit un identifiant d'article, ou un titre + texte arabe, et une image facultative. L'API web rejette tout de suite les entrées vides, trop courtes (< 5 mots), les images de plus de 15 Mo ou de format non pris en charge. |
| Jaune | **Orchestrateur** (Python, pas un LLM) | Fixe l'ordre texte → image → fusion, fournit lui-même les arguments des outils (texte, chemin d'image, scores) et relance tout outil qu'un agent a oublié (`ensure()`). C'est lui qui décide ; les LLM ne font que proposer. |
| Violet | **Agents LLM** (3) | Trois agents spécialisés, chacun avec son propre prompt système, sa propre boucle d'appels d'outils et une liste d'outils restreinte (un outil hors de sa liste est refusé avec `tool_not_allowed`) : **1 · texte** → `classify_text`, `analyze_text` ; **2 · image** → `analyze_image`, `calculate_similarity` ; **3 · fusion** → `check_coherence`, `fuse_results`, puis rédaction de la synthèse en français. Ils ne se parlent pas directement : l'orchestrateur les appelle dans l'ordre 1 → 2 → 3 et transmet les résultats via l'état partagé de l'analyse. Les trois utilisent le même modèle (ovale), réglé par la ligne `model:` de `agent/config.yaml`. Le LLM choisit les outils mais ne voit jamais le corps de l'article. |
| Rouge | **Garde-fous** | Détection d'injection de prompt, contrôle de la synthèse, validation Pydantic du JSON final, bascule en mode déterministe si le LLM est indisponible. |
| Vert | **Serveur MCP et outils** | 10 outils déterministes exposés en stdio. Chacun renvoie un résultat JSON, ou `{error, message, retryable}`. Le serveur ne dépend d'aucun LLM. |
| Gris | **Modèles locaux et données** | Modèles chargés par le serveur (classifieur, CLIP, BLIP, NER), configuration des seuils de cohérence et corpus. |
| Orange | **Humain dans la boucle** | L'orchestrateur peut suspendre l'analyse pour poser une question à l'utilisateur (`ask_human`), dans deux cas : libérer ou non un article mis en quarantaine pour injection de prompt, et choisir la bonne catégorie parmi le top 3 quand la confiance du classifieur est < 0,5. Dans l'interface web, la question s'affiche comme une carte avec des boutons (`/api/analyze` renvoie 202 + la question, `/api/analyze/{session}/answer` reprend la même analyse) ; en ligne de commande, avec `--interactive`. Sans réponse en 5 min, ou sans utilisateur connecté (évaluations, API), le comportement prudent s'applique. Chaque décision est enregistrée dans `meta.decisions_humaines`. |
| Turquoise | **Sorties** | JSON final validé (clés en français) et trace de chaque appel (outil, latence, jetons). |

Flèches : trait plein = appel ; double trait = protocole MCP ; pointillés = données lues ou écrites.

---

## 2. Séquence de la boucle de l'agent (mode `multi`)

```mermaid
sequenceDiagram
    autonumber
    actor U as Utilisateur
    participant O as Orchestrateur
    participant AT as Agent texte (LLM)
    participant AI as Agent image (LLM)
    participant AF as Agent fusion (LLM)
    participant S as Serveur MCP

    U->>O: article id, ou texte + image
    O->>S: get_article(id)
    S-->>O: titre, texte, chemin d'image
    O->>O: detect_injection(titre, texte)
    opt motif d'injection détecté
        rect rgba(217,130,43,0.12)
        O-->>U: question : « Le LLM doit-il quand même lire l'article ? » + passage suspect
        U->>O: Garder en quarantaine (défaut) / Libérer l'article
        end
        Note over O: garder ou pas de réponse : quarantaine, la suite se fait sans LLM et une revue humaine est demandée.<br/>libérer : faux positif, analyse normale (alerte conservée)
    end

    rect rgba(122,79,181,0.08)
    Note over O,S: Agent 1 · texte
    O->>S: preprocess_text(texte), appel direct
    loop au plus max_steps tours, arrêt dès que les outils requis ont répondu
        O->>AT: prompt text_agent + titre entre balises (donnée, pas instruction) + outils autorisés
        AT-->>O: tool_calls : classify_text, analyze_text
        O->>O: remplace les arguments du LLM par les vraies valeurs (texte de l'article)
        O->>S: classify_text(texte), analyze_text(texte)
        S-->>O: catégorie, confiance, top3 / mots-clés, entités, résumé
        O-->>AT: résultats des outils (JSON)
    end
    O->>S: ensure() : lance tout outil requis que le LLM n'a pas appelé (+ alerte)
    end

    opt confiance de classify_text < 0,5
        rect rgba(217,130,43,0.12)
        O-->>U: question : « Laquelle est la bonne ? » 1. top1 · 2. top2 · 3. top3 · je ne sais pas
        U->>O: choix de l'utilisateur
        end
        Note over O: choix : la catégorie est remplacée (source humain) avant les agents image et fusion.<br/>je ne sais pas ou pas de réponse : catégorie laissée incertaine, revue humaine demandée
    end

    rect rgba(59,110,165,0.08)
    Note over O,S: Agent 2 · image, seulement si une image est fournie
    O->>AI: prompt image_agent + outils autorisés : analyze_image, calculate_similarity
    AI-->>O: tool_calls
    O->>S: analyze_image(chemin), calculate_similarity(titre + résumé, chemin)
    S-->>O: catégorie visuelle, légende / score CLIP
    end

    rect rgba(60,140,85,0.08)
    Note over O,S: Agent 3 · fusion, outils seulement si texte ET image
    O->>AF: prompt fusion_agent + outils autorisés : check_coherence, fuse_results
    AF-->>O: tool_calls
    O->>S: check_coherence(catégories, confiances, score CLIP)
    S-->>O: statut élevée / faible / indéterminée + règle + alertes
    O->>S: fuse_results(tous les résultats)
    S-->>O: JSON assemblé + synthèse brouillon déterministe
    end

    O->>AF: prompt fusion_synthesis : rédige la synthèse à partir des données des outils uniquement
    AF-->>O: synthèse candidate
    O->>O: guard_synthesis : accepte la synthèse ou garde le brouillon
    O->>O: validation Pydantic, fusion des alertes, meta + trace
    opt JSON non conforme
        O->>S: nouvel appel à l'outil de la section invalide, puis fuse_results
        Note over O,S: toujours invalide : section mise à null + alerte, puis nouvelle validation
    end
    O-->>U: JSON final en français
```

Les deux échanges en orange sont les points d'**intervention humaine** : l'analyse est suspendue (la même
exécution attend la réponse, rien n'est sauvegardé entre les requêtes), puis reprend avec le choix de l'utilisateur.

Les trois agents ne communiquent pas entre eux : chacun reçoit de l'orchestrateur sa tâche et ses outils,
et les résultats de l'agent texte servent d'entrée à l'agent image (titre + résumé pour la similarité CLIP),
puis à l'agent fusion. En bref : les **agents LLM décident quels outils appeler**, l'**orchestrateur décide avec quelles données**, et le
**serveur calcule**. Les valeurs du JSON final viennent toutes des outils ; le LLM n'écrit que la phrase
de synthèse, et celle-ci est vérifiée avant d'être gardée. En mode `single`, un seul agent dispose des 6
outils ; en mode `deterministic` (ou sans clé API), aucun LLM n'est appelé et l'ordre est fixe.

---

## 3. Arbre de décision des garde-fous

```mermaid
flowchart TD
    A(["Requête reçue"]) --> B{"Texte et image<br/>tous deux absents ?"}
    B -- oui --> X1["Rejet HTTP 400<br/>Fournissez un texte, une image, ou les deux"]
    B -- non --> C{"Texte présent<br/>mais moins de 5 mots ?"}
    C -- oui --> X2["Rejet HTTP 400"]
    C -- non --> D{"Image fournie mais vide,<br/>plus de 15 Mo ou format inconnu ?"}
    D -- oui --> X3["Rejet HTTP 400"]
    D -- non --> E{"LLM disponible ?<br/>clé API, modèle joignable"}
    E -- non --> E1["Mode déterministe<br/>+ alerte LLM indisponible"]
    E -- oui --> F
    E1 --> F{"Motif d'injection dans<br/>le titre ou le texte ?"}
    F -- oui --> Q1{"Utilisateur connecté<br/>et mode avec LLM ?"}
    Q1 -- oui --> Q2[/"Question à l'utilisateur :<br/>le LLM doit-il lire l'article ?"/]
    Q2 -- "Libérer : faux positif" --> F2["Analyse normale<br/>+ alerte quarantaine levée"]
    Q2 -- "Garder, ou pas de réponse en 5 min" --> F1
    Q1 -- non --> F1["Quarantaine : plus aucun appel au LLM<br/>outils déterministes seulement<br/>revue humaine requise"]
    F -- non --> G
    F2 --> G
    F1 --> G{"Texte majoritairement arabe ?"}
    G -- non --> G1["Hors périmètre : erreur not_arabic<br/>catégorie et analyse = null + alerte"]
    G -- oui --> H{"Confiance de classification<br/>inférieure à 0,5 ?"}
    H -- oui --> Q3{"Utilisateur connecté ?"}
    Q3 -- oui --> Q4[/"Question à l'utilisateur :<br/>choisir parmi le top 3"/]
    Q4 -- "option 1, 2 ou 3" --> H2["Catégorie = choix de l'utilisateur<br/>source humain, confiance du modèle gardée<br/>pas de revue nécessaire"]
    Q4 -- "je ne sais pas, ou pas de réponse" --> H1
    Q3 -- non --> H1["Alerte : catégorie peu fiable<br/>top3 conservé, revue humaine requise"]
    H -- non --> I
    H1 --> I
    H2 --> I
    G1 --> I{"Image lisible ?"}
    I -- "non : absente, introuvable, illisible" --> I1["Analyse texte seul<br/>champs image = null + alerte"]
    I -- oui --> J
    I1 --> K1["Cohérence indéterminée<br/>règle image_absente"]

    subgraph COH["check_coherence, règles appliquées dans cet ordre"]
        J{"Catégorie visuelle<br/>= generic ?<br/>portrait, logo, archive"}
        J -- oui --> K2["Indéterminée<br/>image_generique"]
        J -- non --> L{"Confiance texte < 0,5<br/>ou image < 0,4 ?"}
        L -- oui --> K3["Indéterminée + alerte<br/>confiance_faible"]
        L -- non --> M{"Catégories compatibles<br/>ET score CLIP ≥ seuil haut ?"}
        M -- oui --> K4["Cohérence élevée"]
        M -- non --> N{"Catégories incompatibles<br/>OU score CLIP < seuil bas ?"}
        N -- oui --> K5["Cohérence faible + alerte d'incohérence<br/>l'image ne doit pas servir de preuve"]
        N -- non --> K6["Indéterminée<br/>cas intermédiaire, ambigu"]
    end

    K1 --> S
    K2 --> S
    K3 --> S
    K4 --> S
    K5 --> S
    K6 --> S
    S{"Synthèse du LLM :<br/>vide, trop longue, motif d'injection,<br/>ou reprend l'image alors que la cohérence n'est pas élevée ?"}
    S -- oui --> S1["Rejetée : brouillon déterministe<br/>texte seul si cohérence non élevée"]
    S -- non --> S2["Synthèse LLM acceptée"]
    S1 --> V
    S2 --> V{"JSON final conforme<br/>au schéma Pydantic ?"}
    V -- oui --> Z(["Réponse : schema_valide = true"])
    V -- non --> R1["Section invalide renvoyée<br/>à l'outil qui l'a produite<br/>nouvel appel, puis fuse_results"]
    R1 --> V2{"Conforme ?"}
    V2 -- oui --> Z
    V2 -- non --> R2["Section vidée : null + alerte<br/>jamais inventée, puis fuse_results"]
    R2 --> V3{"Conforme ?"}
    V3 -- oui --> Z
    V3 -- non --> Z2(["Réponse : schema_valide = false<br/>+ schema_erreurs"])

    classDef rejet fill:#fde8e8,stroke:#b54a4a,color:#3f1515
    classDef alerte fill:#fff4dc,stroke:#b8860b,color:#3a2c00
    classDef ok fill:#e6f5ea,stroke:#3c8c55,color:#123a1f
    classDef indet fill:#eeeeee,stroke:#777,color:#222
    classDef humain fill:#ffe9d6,stroke:#d9822b,color:#3d2000
    class X1,X2,X3,G1,K5,S1,Z2 rejet
    class E1,F1,H1,I1,K3,R1,R2 alerte
    class K4,S2,Z ok
    class K1,K2,K6 indet
    class Q2,Q4,F2,H2 humain
```

### Comment lire l'arbre

| Situation | Où elle est traitée | Réaction |
|---|---|---|
| **Entrée invalide** : vide, trop courte, image illisible ou trop lourde | `web/app.py`, `server/tools/vision.py` | Rejet 400 avant l'analyse, ou erreur outil `{error, message, retryable}` puis analyse du texte seul. Le système ne remplit jamais les champs image lui-même. |
| **Hors périmètre** : texte non arabe | `classify_text` / `analyze_text` → `not_arabic` | Pas de catégorie inventée : `null` + alerte. |
| **Confiance faible** : texte < 0,5, image < 0,4 | `tools_text.py`, `check_coherence`, `ask_text_category` | Texte : l'agent demande à l'utilisateur de choisir parmi le top 3 ; son choix remplace la catégorie pour la suite de l'analyse. Sans réponse (ou image peu fiable) : alerte « peu fiable », la cohérence passe en `indeterminee`, la synthèse se fonde sur le texte seul et une revue humaine est demandée. |
| **Cas ambigu** : image générique, score CLIP entre les deux seuils, score indisponible | `check_coherence` | `indeterminee` : le système préfère ne pas conclure plutôt que conclure à tort. |
| **Contradiction** : catégories incompatibles ou score très bas | `check_coherence` | `coherence_faible` + alerte explicite ; l'image est exclue de la synthèse. |
| **Injection de prompt** dans l'article | `analyze_article`, `ask_release_quarantine`, `agent/guards.py` | L'utilisateur voit le passage suspect et peut libérer l'article s'il s'agit d'un faux positif. Sinon (choix par défaut, ou pas de réponse), quarantaine : l'analyse continue avec les seuls outils déterministes (ils ne peuvent pas être manipulés par le texte), aucun appel au LLM, `meta.revue_humaine_requise = true`, et la synthèse ne reprend pas la phrase suspecte. |
| **LLM défaillant** | `tool_loop` | Une erreur du LLM fait basculer sur le mode déterministe ; une synthèse suspecte est remplacée par le brouillon déterministe. |
| **JSON non conforme** | `repair_schema` | La section invalide est renvoyée à l'outil qui l'a produite (un nouvel essai), puis, si elle reste invalide, elle est vidée (`null` + alerte). Le détail figure dans `meta.reparations_schema`. |

Seuils actuels (`server/config/coherence.yaml`) : bas = 0,2324, haut = 0,2394, choisis sur les courbes précision/rappel du DEV (`reports/phase3_calibration/threshold_justification.md`), encore marqués **provisoires** (étiquettes non vérifiées par un humain).
