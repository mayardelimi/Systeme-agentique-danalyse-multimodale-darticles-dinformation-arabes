# Architecture and decisions (completion of the original repository)

```
article id / (title, text, image) ──► ORCHESTRATOR (Python, no LLM call)
                                       │ get_article, injection scan, failure handling, fallbacks
        ┌──────────────────────────────┼───────────────────────────────┐
   TEXT AGENT (LLM)              IMAGE AGENT (LLM)              FUSION AGENT (LLM)
 classify_text, analyze_text   analyze_image, calculate_sim.   check_coherence, fuse_results
 (+ preprocess_text, det.)                                      + French synthesis (guarded)
                    └────────────── MCP server (stdio, no LLM) ──────────────┘
```
* **Server = deterministic functions + local models.** Tools: `ping, get_article, preprocess_text, classify_text,
  analyze_text` (unchanged) + `analyze_image, classify_image, calculate_similarity, check_coherence, fuse_results`.
  Error contract unchanged for every tool: `{error, message, retryable}`.
* **The system, not the LLM, supplies tool arguments** (article body, image path, scores): the LLM only picks tools. The
  article body never enters the LLM context, which removes copy errors and most prompt-injection surface. Tool results are
  passed as data; a regex detector adds an alert; summaries containing injection patterns are not forwarded.
* **The final JSON is assembled by `fuse_results` from tool outputs and validated with Pydantic** (`agent/schema.py`).
  The LLM contributes only `synthese`; `guard_synthesis` rejects it if coherence is not high and it reuses the image description.
* **LLM budget**: multi mode ≈ 4 LLM calls/article (text 1, image 1, fusion 2); the loop stops as soon as the required tools
  have answered. `single` = one agent with all 6 tools (comparison baseline). `deterministic` = 0 LLM call (fixed order, template synthesis).
  If the API key is missing the run falls back to deterministic and says so in `alertes`.
* **Orchestrator is not an LLM** on purpose (its decisions are fixed by the PDF workflow). If a specialist skips a required tool,
  the orchestrator runs it and adds an alert (also counted by the tool-call metric).

## Image models (all configurable in `server/config/models.yaml` / env)
| role | model | notes |
|---|---|---|
| image embedding + English zero-shot prompts | `clip-ViT-B-32` (sentence-transformers) | ~600 MB, 512-d, CPU OK |
| Arabic/multilingual text embedding | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | text tower distilled to match `clip-ViT-B-32`'s text space, so it is paired **only** with that image encoder; ~50 languages, to be checked for Arabic with `scripts/download_models.py` |
| captioning (optional) | `Salesforce/blip-image-captioning-base` | English captions, ~1 GB, a few seconds/image on CPU; `CAPTIONING_ENABLED=0` disables it |
Limits: CLIP text towers see ~77 tokens, so only the title (+ first summary sentences, 300 chars) is encoded. Captions are English.
CLIP measures semantic alignment, **not** truth. Zero-shot categories depend on the prompts in `visual_categories.yaml`.
Similarity: `cos(A,B) = A·B / (‖A‖‖B‖)`, computed on L2-normalised embeddings (`vision.cosine_similarity`).

## Coherence rule (`server/config/coherence.yaml`)
generic image or low confidence -> `indeterminee`; compatible table AND CLIP ≥ high -> `coherence_elevee`;
incompatible table OR CLIP < low -> `coherence_faible` + alert; otherwise `indeterminee`. No image / no text category -> `indeterminee`.
**Thresholds 0.2324 / 0.2394** chosen from dev precision/recall curves (`scripts/run_threshold_justification.py`); still flagged provisional (labels not human-verified).

## Changes to the original repository
Renamed `agent/ config.yaml` -> `agent/config.yaml` (prompt YAML fixed); `builders/build_keyword_idf.py` (import + output path
`server/models/`); `requirements.txt` cleaned; `server/server.py` (registration, image path resolved under `data/images/`, was `data/`);
`tools_text.py` (unused `import mcp` removed); `.gitignore`. `server/stubs.py` is untouched and unused. `builders/build_corpus.py` is untouched
(its normaliser duplicates `normalize_arabic`; a test checks they stay identical).
