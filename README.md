# Miroir des Nouvelles · Multimodal agentic system for analyzing Arabic news articles

> *Système agentique d'analyse multimodale d'articles d'information arabes*

An agentic system that reads an **Arabic news article** (text, image, or both) and returns a **validated, structured French JSON report**: topic category, keywords, named entities, extractive summary, image caption and visual category, a **text–image coherence verdict**, a short synthesis, alerts, and a full execution trace.

Three specialised **LLM agents** (text, image, fusion) decide *which* tools to call; a **deterministic Python orchestrator** decides *with which data*; and an **MCP server** running only **local models** (TF‑IDF + LinearSVC, CAMeL NER, CLIP, BLIP) does the computing. The LLM never sees the article body and only writes the final synthesis sentence, which is itself checked by a guard before it is kept.


---

## Table of contents

1. [Highlights](#highlights)
2. [Screenshots](#screenshots)
3. [Architecture](#architecture)
4. [How an analysis runs (multi-agent mode)](#how-an-analysis-runs-multi-agent-mode)
5. [Guardrails and decision tree](#guardrails-and-decision-tree)
6. [The agents](#the-agents)
7. [The LLM](#the-llm)
8. [The MCP server and its tools](#the-mcp-server-and-its-tools)
9. [Arabic text normalization](#arabic-text-normalization)
10. [Text–image coherence](#textimage-coherence)
11. [Human in the loop](#human-in-the-loop)
12. [Output format](#output-format)
13. [Installation](#installation)
14. [Configuration](#configuration)
15. [Usage](#usage)
16. [Web API reference](#web-api-reference)
17. [Data and model building](#data-and-model-building)
18. [Evaluation](#evaluation)
19. [Tests](#tests)
20. [Project structure](#project-structure)
21. [Limitations](#limitations)
22. [License](#license)

---

## Highlights

- **Multimodal**: text only, image only, or text + image. Coherence is computed only when both are present.
- **3 specialised LLM agents + 1 non‑LLM orchestrator** (`multi` mode, default). Also a `single` agent baseline and a fully `deterministic` mode with no LLM at all.
- **MCP (Model Context Protocol) server over stdio** exposing 10 deterministic tools. Swapping the LLM is a one‑line change in `agent/config.yaml`; the server is untouched.
- **Local models only on the server side**: TF‑IDF + calibrated LinearSVC trained on SANAD (7 categories), CAMeL Tools NER, TextRank summarizer, CLIP ViT‑B/32 with a multilingual (Arabic‑capable) text tower, BLIP captioning.
- **System‑bound tool arguments**: the LLM only picks tools. The orchestrator injects the real article text, image path and scores, so the LLM cannot mis‑copy values and the prompt‑injection surface is minimal.
- **Guardrails everywhere**: prompt‑injection detection and quarantine, synthesis guard, Pydantic schema validation with automatic repair, deterministic fallback when the LLM is unavailable, explicit uncertainty handling.
- **Human in the loop**: the run can pause to ask the user whether to release a quarantined article, or which of the top‑3 categories is right when the classifier is unsure.
- **Web UI** (FastAPI + vanilla JS) with persistent history (SQLite), mode selector, question cards and a JSON viewer, plus a CLI.
- **Tracing and evaluation**: every LLM and tool call is logged to `eval/trace.jsonl` (latency, tokens, cost); scripts measure classification F1, coherence precision/recall, valid‑JSON rate and correct tool‑call rate.

---

## Screenshots

![Home screen of the web interface](assets/dashboard.png)


| Sports article analysis | clip correlation  |
|---|---|
| ![Dashboard](assets/example2.png) | ![Medical article analysis](assets/example2-2.png) |

The home screen shows the four analysis capabilities (text classification, linguistic analysis, vision with BLIP + CLIP, text–image coherence), the mode picker (**Multi‑agent**, **Agent unique**, **Déterministe**), the MCP status pill (`MCP prêt · 10 outils`) and the server‑side history on the left.
**Sports article with its photo, multi‑agent mode.** The header shows the category, the coherence verdict, the mode, the run time and the synthesis source (`synthèse llm`), followed by the French synthesis, the text card (category, confidence, top‑3, named entities with their CAMeL types) and the image card (photo, BLIP caption, visual category):
Further down: the Arabic extractive summary, the coherence card (verdict **Élevée**, CLIP similarity, the rule that fired and category compatibility) and the collapsible structured JSON output:


---

## Architecture

The full component diagram (from [`docs/diagrams.md`](docs/diagrams.md); labels are in French, as in the code and UI):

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

**Legend**

| Colour | Component | Role |
|---|---|---|
| Blue | **Inputs** | Web UI or CLI. Receives an article id, or a title + Arabic text, and an optional image. The web API rejects empty input, text under 5 words, images over 15 MB or in an unsupported format. |
| Yellow | **Orchestrator** (Python, not an LLM) | Fixes the order text → image → fusion, supplies the tool arguments itself (text, image path, scores) and runs any tool an agent forgot (`ensure()`). It decides; the LLMs only propose. |
| Purple | **LLM agents** (3) | Each has its own system prompt, its own tool loop and a restricted tool list (any other tool is refused with `tool_not_allowed`). They never talk to each other: the orchestrator calls them in order 1 → 2 → 3 and passes results through the shared run state. All three use the model set by `model:` in `agent/config.yaml`. |
| Red | **Guardrails** | Prompt‑injection detection, synthesis guard, Pydantic validation of the final JSON, switch to deterministic mode if the LLM is unavailable. |
| Green | **MCP server and tools** | 10 deterministic tools over stdio. Each returns JSON, or `{error, message, retryable}`. No LLM dependency. |
| Grey | **Local models and data** | Classifier, CLIP, BLIP, NER, coherence thresholds and corpus. |
| Orange | **Human in the loop** | The orchestrator can pause the run and ask the user a question (`ask_human`). |
| Teal | **Outputs** | Validated final JSON (French keys) and a trace of every call (tool, latency, tokens). |

Arrows: solid = call; double = MCP protocol; dotted = data read or written.

**Design principles**

- **Server = deterministic functions + local models.** All reasoning lives in the agent layer.
- **The system, not the LLM, supplies tool arguments.** Parameters bound by the system (article text, image path, scores…) are *hidden* from the tool schemas shown to the LLM (`llm_tools(..., hidden=...)`) and overwritten in `exec_tool` with the real values. The article body never enters the LLM context.
- **The final JSON is assembled by `fuse_results`** from tool outputs and validated with Pydantic (`agent/schema.py`). The LLM contributes only `synthese`.
- **LLM budget**: about 4 LLM calls per article in `multi` mode (text 1, image 1, fusion 2). Each tool loop stops as soon as the required tools have answered.
- **The orchestrator is deliberately not an LLM**: its decisions are fixed by the workflow. If a specialist skips a required tool, the orchestrator runs it and adds an alert (also counted by the tool‑call metric).

Step by step (`agent/agent.py → analyze_article`):

1. **LLM availability check.** If the API key for the configured provider is missing, the run switches to `deterministic` and says so in `alertes`.
2. **Load the article.** Either from the corpus via `get_article(id)` (SANAD corpus or MUNIChus CSV) or from the input text / image.
3. **Clean once.** `clean_article` strips tashkeel and tatweel from title and text, keeping the originals as `title_original` / `text_original` (see [Arabic text normalization](#arabic-text-normalization)).
4. **Injection scan.** `detect_injection(title, text)`. If a pattern matches, the user may be asked to release the article; otherwise it is **quarantined** (no LLM call at all, deterministic tools only, human review required).
5. **Agent 1 · text.** `preprocess_text` (direct call), then the LLM loop with `classify_text` and `analyze_text`; `ensure()` completes anything skipped.
6. **Low‑confidence category?** If confidence < 0.5, the user may pick among the top 3 before the next agents run.
7. **Agent 2 · image** (only when an image is given). `analyze_image`, then `calculate_similarity` between the title + summary and the image (only if the image could be read).
8. **Agent 3 · fusion.** `check_coherence` + `fuse_results` (tools only when both text and image exist), then a second LLM call writes a 2–3 sentence French synthesis from the tool JSON only.
9. **Finalize.** `guard_synthesis` accepts or rejects the LLM synthesis, uncertainty rules are applied, `meta` is filled (tools called by the LLM, tools completed by the orchestrator, refused calls, human decisions, trace summary).
10. **Validate and repair.** Pydantic validation; on failure the faulty section is sent back to the tool that produced it, then emptied (`null` + alert) if it is still invalid.

The three agents do not talk to each other: the **LLM agents decide which tools to call**, the **orchestrator decides with which data**, and the **server computes**. In `single` mode one agent has all 6 analysis tools; in `deterministic` mode (or with no API key) no LLM is called and the order is fixed.

## The agents

| Agent | Prompt key (`agent/config.yaml`) | Allowed tools | Notes |
|---|---|---|---|
| **Orchestrator** | none (Python) | all, by direct call | `analyze_article`: routing, argument binding, `ensure()`, human questions, finalize, validation and repair. |
| **Text agent** (`agent_texte`) | `text_agent` | `classify_text`, `analyze_text` | Receives only the article id and title (wrapped in `<titre>` tags as data, not instructions). `preprocess_text` is called directly by the orchestrator. |
| **Image agent** (`agent_image`) | `image_agent` | `analyze_image`, `calculate_similarity` | `calculate_similarity` is offered only when there is text (title or summary) to compare with. |
| **Fusion agent** (`agent_fusion`) | `fusion_agent`, `fusion_synthesis` | `check_coherence`, `fuse_results` | Tool round only when both text and image exist; then writes the French synthesis from `<donnees_outils>` JSON. |
| **Single agent** (`agent_unique`, `single` mode) | `single_agent` | the 6 analysis tools | Comparison baseline. `fuse_results` is re‑run at the end with the complete state. |

The generic loop `tool_loop` restricts each agent to its tools, rejects unknown tools (`tool_not_allowed`) and non‑object arguments (`invalid_tool_arguments`), stops as soon as the required tools have answered, and breaks repeat loops from small local models.

---

## The LLM

- **Provider‑agnostic via [LiteLLM](https://github.com/BerriAI/litellm)** (`agent/llm.py`). The model is the `model:` line of `agent/config.yaml`; currently `groq/openai/gpt-oss-20b`. Gemini (`gemini/...`) and local Ollama (`ollama/...`, no key) are also supported.
- **API keys** are read from `.env` (`GROQ_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`). Ollama needs none (`OLLAMA_API_BASE`, default `http://localhost:11434`).
- **Retries** on timeout, rate limit and 5xx: `llm_retries` times with exponential back‑off `llm_retry_wait_s · 2^n` (10, 20, 40 s by default, because Groq limits tokens per minute).
- **Models without native tool calling** are handled automatically: the tools are described in the prompt and the model answers in JSON, which is parsed back into tool calls.
- **Cost metric**: from `llm_pricing` in the config, else LiteLLM's price table; 0 for Ollama.
- **Secrets** are never passed to the MCP server process (environment variables containing `API_KEY`, `SECRET`, `TOKEN`, `PASSWORD` are filtered) and are redacted from traces.

---

## The MCP server and its tools

`server/server.py` is an MCP server (`FastMCP` / `MCPServer`, stdio transport) named `arabic-news`. It is started automatically by the agent (`server_command` in the config). Every tool returns a JSON object, or the error contract:

```json
{"error": "<code>", "message": "<plain text>", "retryable": false}
```

| Tool | File | What it does | Model / method |
|---|---|---|---|
| `ping` | `server.py` | Health check. | none |
| `get_article` | `server.py` | Fetch an article by id from `data/corpus.json` (SANAD) or the MUNIChus CSV; resolves the image path under `data/images/`. | none |
| `preprocess_text` | `tools/tools_text.py` | Normalize Arabic text (`normalize_arabic`). | CAMeL Tools (regex fallback) |
| `classify_text` | `tools/tools_text.py` | Topic among `culture, finance, medical, politics, religion, sports, tech`, with confidence, top 3 and `low_confidence` (< 0.5). Rejects non‑Arabic text and texts under 5 words. | TF‑IDF + calibrated LinearSVC (`server/models/tfidf_svc.joblib`) |
| `analyze_text` | `tools/tools_analysis.py` | Keywords, named entities and an extractive summary. Needs at least 20 words. `entities = null` means NER was not computed, `[]` means none found. | TF‑IDF keywords with corpus IDF (`keyword_idf.joblib`), CAMeL Tools NER, TextRank with a lead prior |
| `analyze_image` | `tools/tools_image.py` | Visual category (7 topics + `generic`), confidence, top 3, `generique`, plus an English caption. | CLIP `clip-ViT-B-32` zero‑shot + BLIP `blip-image-captioning-base` |
| `classify_image` | `tools/tools_image.py` | Same category output as `analyze_image`, without caption (faster). | CLIP zero‑shot |
| `calculate_similarity` | `tools/tools_similarity.py` | Cosine similarity between a short Arabic text (title + summary, ≤ 300 chars sent) and the image, in a shared CLIP space. | `clip-ViT-B-32` image tower + `clip-ViT-B-32-multilingual-v1` text tower |
| `check_coherence` | `tools/tools_coherence.py` | Verdict `coherence_elevee` / `coherence_faible` / `indeterminee` with the rule that fired, an explanation and alerts. | Rules + thresholds in `server/config/coherence.yaml` |
| `fuse_results` | `tools/tools_coherence.py` | Assembles the final French JSON from all tool results and writes a deterministic draft synthesis. | none |

Image handling (`server/tools/vision.py`): local paths only by default (`ALLOW_IMAGE_URLS=1` enables downloads), max 15 MB, formats jpg/png/webp/bmp/gif, decoding errors become `image_decode_failed` / `unsupported_image_format`. Every tool is wrapped by `safe_tool`, so no stack trace or secret can leak.

**Image models** (configurable in `server/config/models.yaml` or env):

| Role | Model | Notes |
|---|---|---|
| Image embedding + English zero‑shot prompts | `clip-ViT-B-32` (sentence‑transformers) | ~600 MB, 512‑d, CPU OK |
| Arabic / multilingual text embedding | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | Distilled into the same space as `clip-ViT-B-32`; pair it **only** with that image encoder |
| Captioning (optional) | `Salesforce/blip-image-captioning-base` | English captions, ~1 GB; `CAPTIONING_ENABLED=0` disables it |

Zero‑shot category prompts live in `server/config/visual_categories.yaml` (English, several per category) and can be edited freely; no training is involved.

---

## Arabic text normalization

Normalization happens in two layers, on purpose:

1. **Once, before any tool or agent** (`agent/text_clean.py → clean_article`): strip **tashkeel** (U+064B–U+065F, dagger alef U+0670) and **tatweel** (U+0640). Letters are kept as written (hamza, ة, ى). The originals are kept as `title_original` / `text_original`. Every tool, the injection guard and the LLM agents then see the same cleaned text.
2. **Inside the server tools** (`server/tools/tools_text.py → normalize_arabic`): dediacritization, alef unification (إ أ آ ٱ → ا), ى → ي, ة → ه, tatweel removal and whitespace collapsing, using CAMeL Tools with a regex fallback. **This is the exact function used at training time** (`build_corpus`, `train_classifier`, `build_keyword_idf`), so it must not change without retraining.

The keyword tokenizer in `tools_analysis.py` treats tashkeel and tatweel as part of a word (`[ء-ٰٟٱ]+`). The old `[ء-ي]+` pattern split vocalized words such as `الصَّحِيحِ` into fragments like `الص` that came out as keywords; `tests/test_arabic_normalization.py` checks that plain, vocalized and tatweel spellings of the same article give the same results.

---

## Text–image coherence

Rules applied by `check_coherence`, in order:

| # | Condition | Verdict | Rule id |
|---|---|---|---|
| 1 | No usable image | `indeterminee` | `image_absente` |
| 2 | No text category | `indeterminee` | `texte_indisponible` |
| 3 | Visual category `generic` (portrait, logo, archive) | `indeterminee` | `image_generique` |
| 4 | Text confidence < 0.5 or image confidence < 0.4 | `indeterminee` + alert | `confiance_faible` |
| 5 | No CLIP score and incompatible categories | `coherence_faible` + alert | `table_seule` |
| 5b | No CLIP score otherwise | `indeterminee` + alert | `clip_indisponible` |
| 6 | Compatible categories **and** similarity ≥ high threshold | `coherence_elevee` | `table_compatible_et_clip_haut` |
| 7 | Incompatible categories **or** similarity < low threshold | `coherence_faible` + alert (*the image must not be used as proof*) | `table_incompatible_ou_clip_bas` |
| 8 | Anything else (between the thresholds, or partial compatibility) | `indeterminee` | `intermediaire` |

Category compatibility (`server/config/coherence.yaml`):

| Text category | Compatible | Partial |
|---|---|---|
| sports | sports | none |
| finance | finance | politics, tech |
| politics | politics | finance |
| tech | tech | finance, medical |
| medical | medical | tech |
| culture | culture | religion |
| religion | religion | culture |

Current thresholds: **low = 0.2324, high = 0.2394**, chosen from precision/recall curves on the dev pairs (`scripts/run_threshold_justification.py --apply`): low = best precision with incoherence‑alert recall ≥ 0.90, high = best recall with `coherence_elevee` precision ≥ 0.95. They are still flagged **provisional** (`provisional: true`): only 28 coherent / 30 incoherent dev pairs, and the coherent ones are original MUNIChus pairs not verified by a human.

CLIP measures **semantic alignment, not truth**. Similarity is `cos(A, B) = A·B / (‖A‖‖B‖)` on L2‑normalized embeddings. CLIP text towers see about 77 tokens, so only the title plus the first summary sentences (300 characters) are encoded.

---

## Human in the loop

The run can pause to ask the user a question in two cases:

| Question | When | Options | Default (no answer within `timeout_s`, or no user connected) |
|---|---|---|---|
| **Release the quarantine?** | An injection pattern was detected in an LLM mode | *Garder en quarantaine* / *Libérer l'article* | Keep the quarantine |
| **Which category is right?** | `classify_text` confidence < 0.5 | top 1, top 2, top 3, *je ne sais pas* | Category left uncertain, human review requested |

- **Web UI**: `POST /api/analyze` answers **HTTP 202** with the question; the browser shows a card with buttons and posts the choice to `/api/analyze/{session_id}/answer`, which resumes the *same* run (it runs as a background task waiting on a future, so nothing is saved between requests).
- **CLI**: `--interactive` prints the question on stderr and reads the option number on stdin (stdout stays pure JSON).
- **Batch, evals, API without `interactive`**: nothing is asked; the cautious default applies.

A human‑chosen category is marked `source: "humain"` and keeps the model's original guess (`categorie_modele`, `confiance_modele`). Every question and answer is recorded in `meta.decisions_humaines`. Configure with `human_in_the_loop.enabled` and `human_in_the_loop.timeout_s` (300 s by default).

---

## Output format

The final JSON (French keys) is validated by `agent/schema.py → ResultatAnalyse`:

```jsonc
{
  "article":         {"id": "...", "titre": "...", "source": "...", "date": "...", "image_path": "..."},
  "pretraitement":   {"nb_mots": 182, "nb_caracteres_normalises": 1034},
  "categorie_texte": {"categorie": "sports", "confiance": 0.998,
                      "top3": [{"category": "sports", "confidence": 0.998}, ...],
                      "faible_confiance": false},
  "analyse_texte":   {"mots_cles": ["..."],
                      "entites": [{"texte": "برشلونة", "type": "ORG", "occurrences": 2}],
                      "resume": "..."},
  "analyse_image":   {"description": "a stadium with a soccer field and a crowd", "description_langue": "en",
                      "categorie_visuelle": "sports", "confiance": 0.97, "top3": [...],
                      "generique": false, "faible_confiance": false},
  "coherence":       {"similarite_clip": 0.279, "compatibilite_categories": "compatible",
                      "statut": "coherence_elevee", "explication": "...", "regle": "...", "seuils": {...}},
  "synthese":        "Le club espagnol FC Barcelona a remporté ...",
  "alertes":         ["..."],
  "meta": {
    "synthese_source": "llm",            // or "modele_deterministe (...reason...)"
    "mode": "multi", "quarantaine": false,
    "revue_humaine_requise": false, "motifs_revue": [],
    "outils_appeles_par_llm": ["classify_text", "analyze_text", "analyze_image", "..."],
    "outils_completes_par_orchestrateur": [], "appels_refuses": [],
    "decisions_humaines": [],
    "trace": {"...": "latency, tokens, cost"},
    "schema_valide": true
  }
}
```

`categorie_texte` and `analyse_image` may be `null` (out of scope, no image, tool failure); `entites` is `null` when NER was not computed. Values come **only** from tools; the LLM writes only `synthese`.

---

## Installation

Requirements: **Python 3.11+**, about 3 GB of disk for the models, a CPU is enough (CUDA is used automatically if present).

```bash
git clone https://github.com/mayardelimi/Systeme-agentique-danalyse-multimodale-darticles-dinformation-arabes.git
cd Systeme-agentique-danalyse-multimodale-darticles-dinformation-arabes

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart   # web UI

# CAMeL Tools data (NER model, used by analyze_text)
camel_data -i ner-arabert            # or: camel_data -i light

# Image models: download and sanity-check CLIP / multilingual CLIP / BLIP (needs internet once)
python scripts/download_models.py    # add --skip-blip to skip captioning
```

**Models and data not shipped in git** (see `.gitignore`):

| File | How to get it |
|---|---|
| `data/corpus.json`, `data/splits/` | `python builders/build_corpus.py` (downloads SANAD with kagglehub) |
| `server/models/tfidf_svc.joblib` | `python builders/train_classifier.py` |
| `server/models/keyword_idf.joblib` | `python builders/build_keyword_idf.py` |
| `data/images/...` | your own licensed images (see [`docs/IMAGE_DATASET.md`](docs/IMAGE_DATASET.md)) |

Without the classifier the system still runs, but `classify_text` returns `model_unavailable`; without the keyword IDF, keywords are ranked by term frequency only; without CAMeL NER, `entites` is `null`.

---

## Configuration

### `.env`

Copy `.env.example` to `.env` (never commit it) and set the key of the provider used in `agent/config.yaml`:

```dotenv
GROQ_API_KEY=...                 # for groq/... models (current default)
# GEMINI_API_KEY=...             # for gemini/... models
OLLAMA_API_BASE=http://localhost:11434   # for local ollama/... models (no key)

# Optional overrides
# DEVICE=cpu                     # auto | cpu | cuda
# CAPTIONING_ENABLED=1
# CLIP_IMAGE_MODEL=clip-ViT-B-32
# CLIP_TEXT_MODEL=sentence-transformers/clip-ViT-B-32-multilingual-v1
# BLIP_MODEL=Salesforce/blip-image-captioning-base
# ALLOW_IMAGE_URLS=0
# COHERENCE_CONFIG=server/config/coherence.yaml
# DATA_DIR=data
# CORPUS_PATH=data/corpus.json
# MUNICHUS_DIR=../datasets/munichus
# CLASSIFIER_PATH=server/models/tfidf_svc.joblib
# KEYWORD_IDF_PATH=server/models/keyword_idf.joblib
# WEB_HISTORY_DIR=data/web_history
```

### `agent/config.yaml`

| Key | Default | Meaning |
|---|---|---|
| `model` | `groq/openai/gpt-oss-20b` | Any LiteLLM model id (`gemini/gemini-2.5-flash`, `ollama/qwen2.5:7b`, ...) |
| `mode` | `multi` | `multi` \| `single` \| `deterministic` |
| `temperature` | `0` | LLM temperature |
| `max_steps` | `8` | Max LLM rounds per agent loop |
| `llm_timeout_s`, `llm_retries`, `llm_retry_wait_s` | `60`, `3`, `10` | Timeout and retry policy |
| `tool_timeout_s` | `180` | Per tool call (the first image call loads CLIP/BLIP) |
| `llm_pricing` | commented | USD per million tokens, for the cost metric |
| `schema_repair_attempts` | `2` | Re‑run the tool, then drop the section |
| `trace_path` | `eval/trace.jsonl` | JSONL trace of every call |
| `server_command` | `["python", "server/server.py"]` | How the MCP server is launched |
| `similarity_text_max_chars` | `300` | Title + summary length sent to CLIP |
| `prompts.*` | | `text_agent`, `image_agent`, `fusion_agent`, `fusion_synthesis`, `single_agent` |
| `human_in_the_loop` | `enabled: true`, `timeout_s: 300` | See [Human in the loop](#human-in-the-loop) |

### Server configs (`server/config/`)

- `coherence.yaml`: thresholds, minimum confidences, compatibility table, French labels.
- `models.yaml`: device, CLIP/BLIP model names, captioning switch, `logit_scale`.
- `visual_categories.yaml`: English zero‑shot prompts per visual category.

---

## Usage

### Web interface

```bash
uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Paste an Arabic article in the text box, optionally attach an image (paperclip), choose the mode (Multi‑agent, Agent unique, Déterministe) and send. Ready‑made samples are under **Exemples d'articles**. Each analysis is stored in the server‑side history (`data/web_history/history.db` + thumbnails), which survives reloads and restarts and can be searched or deleted from the sidebar.

### Command line

```bash
# Article from the corpus, mode from config.yaml (multi by default)
python agent/client.py --article sanad_000006

# Other modes
python agent/client.py --article sanad_000006 --mode single
python agent/client.py --article sanad_000006 --mode deterministic   # no LLM

# Your own text and image
python agent/client.py --text-file article.txt --title "العنوان" --image photo.jpg

# Ask me when the agent is unsure (quarantine / uncertain category)
python agent/client.py --article sanad_000006 --interactive

# Save the JSON
python agent/client.py --article sanad_000006 --out result.json

# Legacy free-form prompt (single loop over all tools)
python agent/client.py "Analyse l'article sanad_000006"
```

The CLI prints the final JSON on stdout and exits with code 1 if the result is an error.

---

## Web API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | `{status, model, default_mode, mcp_tools}`, or 503 if the MCP session is down |
| `POST` | `/api/analyze` | Multipart form: `title`, `content`, `source`, `published_date`, `mode`, `interactive`, `image`. Returns 200 + final JSON, or **202** + `{status: "question", session_id, question}` |
| `POST` | `/api/analyze/{session_id}/answer` | JSON `{question_id, answer}`; resumes the run (202 again or 200 with the result) |
| `GET` | `/api/history?limit=200` | Past analyses |
| `GET` | `/api/history/{id}` | One analysis (input text + full result) |
| `GET` | `/api/history/{id}/image` | Stored thumbnail |
| `DELETE` | `/api/history/{id}` | Delete an analysis |

Input checks: text or image required; text needs at least 5 words; image ≤ 15 MB with extension `.jpg .jpeg .png .webp .bmp .gif`; `mode` in `multi | single | deterministic`. One MCP session is shared by the app and analyses are serialized with a lock.

## Evaluation

| Script | Measures |
|---|---|
| `eval/eval_classification.py [--limit N]` | Macro‑F1, low‑confidence rate and errors of `classify_text` on the held‑out test split → `eval/results/classification.json` |
| `eval/calibrate_thresholds.py [--apply]` | CLIP thresholds from dev pairs (target recall 0.90 / precision 0.95) |
| `scripts/run_threshold_justification.py --apply` | Precision/recall curves and report used for the current thresholds |
| `eval/eval_coherence.py [--mode ...]` | Precision/recall of the incoherence alert and a 3‑class confusion table on test pairs with frozen thresholds |
| `eval/eval_agent.py --ids ... --modes multi single` | Valid‑JSON rate, correct tool‑call rate, mean latency, tokens, failures |
| `eval/eval_tool_choice.py` | Correct tool‑call rate on a fixed 30‑case set (10 text+image, 5 text only, 5 image only, 3 missing image, 3 mismatched image, 4 hidden prompt injections). `--dry-run`, `--rescore`, `--model`, `--limit`; checkpointed |
| `eval/tool_calls.py` | The expected‑tools rule used by the metric (mirrors the orchestrator routing) |

Every LLM and tool call is appended to `eval/trace.jsonl` (agent, tool, arguments with secrets redacted, latency, tokens, cost), and each result carries a trace summary in `meta.trace`.

Typical run:

```bash
python scripts/download_models.py
python eval/eval_classification.py
python eval/calibrate_thresholds.py --apply
python eval/eval_coherence.py
python eval/eval_agent.py --pairs-split test --modes multi single
python eval/eval_tool_choice.py --modes multi single
```

---

## Tests

```bash
python -m pytest tests -q
```

| File | Covers |
|---|---|
| `test_agent.py` | Workflow in all modes, routing, `ensure()`, schema repair, guards |
| `test_human_in_loop.py` | Quarantine release, category choice, timeouts and defaults |
| `test_arabic_normalization.py` | Tashkeel/tatweel cleaning, keyword tokenizer, same results for plain / vocalized / tatweel spellings |
| `test_text_tools.py`, `test_vision.py`, `test_coherence.py` | Tool behaviour and error contract, coherence rules |
| `test_tool_calls.py` | Expected‑tools metric |
| `test_calibration.py` | Threshold selection |
| `test_web_api.py` | FastAPI endpoints, input validation, 202 question flow, history |
| `test_mcp_client_and_e2e.py`, `test_mcp_integration.py` | Real MCP stdio session (skipped if `mcp` is not installed) |
| `test_models_real.py` | Real CLIP/BLIP checks, opt‑in with `RUN_MODEL_TESTS=1` |

The unit tests use fake encoders and a fake classifier (`tests/support.py`) to check plumbing and decision logic; they are **not** evidence of model quality. Real‑model checks are opt‑in, and quality is measured by the `eval/` scripts.

---

## Project structure

```
.
├── agent/                     # agentic client (LLM side)
│   ├── agent.py               # orchestrator, 3 agents, tool loop, human in the loop, finalize, schema repair
│   ├── client.py              # CLI + MCP stdio session
│   ├── config.yaml            # model, mode, prompts, limits, human in the loop
│   ├── guards.py              # prompt-injection detection, synthesis guard
│   ├── llm.py                 # LiteLLM wrapper: keys, retries, prompt-based tool calling, cost
│   ├── schema.py              # Pydantic schema of the final JSON
│   ├── text_clean.py          # tashkeel + tatweel stripped once, up front
│   ├── toolbox.py             # MCP tool calls with timeout + tracing (and in-process registry for tests)
│   └── tracing.py             # JSONL tracer with secret redaction
├── server/                    # MCP server (no LLM)
│   ├── server.py              # tool registration, get_article, ping
│   ├── config/                # coherence.yaml, models.yaml, visual_categories.yaml
│   ├── models/                # tfidf_svc.joblib, keyword_idf.joblib (not in git)
│   └── tools/                 # tools_text, tools_analysis, tools_image, tools_similarity,
│                              # tools_coherence, vision, common
├── web/                       # FastAPI app + static UI (index.html, app.js, style.css), history.py
├── builders/                  # build_corpus, train_classifier, build_keyword_idf
├── eval/                      # evaluation scripts (outputs such as trace.jsonl are generated, not in git)
├── scripts/                   # model download, calibration and validation phases, UI check
├── notebooks/                 # train_tfidf_svc.ipynb
├── tests/                     # unittest / pytest suite
├── data/                      # corpus, splits, images, image pairs, web history (mostly not in git)
├── docs/                      # ARCHITECTURE.md, diagrams.md, IMAGE_DATASET.md, master plan.md
├── assets/                    # screenshots used in this README
├── requirements.txt
├── .env.example
└── LICENSE
```

---

## Limitations

- **Coherence thresholds are provisional**: calibrated on a small dev set (28 coherent / 30 incoherent pairs) whose coherent pairs were not verified by a human.
- **CLIP measures alignment, not truth**: a matching photo does not prove an article is true, and the zero‑shot categories depend on the English prompts.
- **Captions are in English** (BLIP) and short texts only reach CLIP (about 77 tokens).
- **Seven topics only** (SANAD labels); other topics get the closest label with a low confidence, which triggers the uncertainty rules.
- **Regex‑based injection detection** catches common English and Arabic phrasings, not every possible attack; the main defence is that the LLM never sees the article body and never supplies tool arguments.
- `sentence-transformers` compatibility with `transformers` 5.x is not verified in `requirements.txt`.
- Run state is in memory per request; only the web history (input text + final result) is persisted.

More design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/diagrams.md`](docs/diagrams.md), [`docs/IMAGE_DATASET.md`](docs/IMAGE_DATASET.md).

---

## License

Released under the [Apache License 2.0](LICENSE).
