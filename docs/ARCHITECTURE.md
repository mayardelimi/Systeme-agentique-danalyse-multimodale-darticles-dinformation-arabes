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
  text and single agents see a delimited, truncated article excerpt (`prompt_budget.text_agent_article_chars`, 0 = title
  only); the image and fusion agents never see the article body. Articles with an injection pattern never reach the LLM. Tool results are
  passed as data; a regex detector adds an alert; summaries containing injection patterns are not forwarded.
* **The final JSON is assembled by `fuse_results` from tool outputs and validated with Pydantic** (`agent/schema.py`).
  The LLM contributes only `synthese`; `guard_synthesis` rejects it if coherence is not high and it reuses the image description.
* **LLM budget**: multi mode ≈ 4 LLM calls/article (text 1, image 1, fusion 2); the loop stops as soon as the required tools
  have answered. `single` = one agent with all 6 tools (comparison baseline). `deterministic` = 0 LLM call (fixed order, template synthesis).
  If the API key is missing the run falls back to deterministic and says so in `alertes`.
* **Orchestrator is not an LLM** on purpose (its decisions are fixed by the PDF workflow). If a specialist skips a required tool,
  the orchestrator runs it and adds an alert (also counted by the tool-call metric).

## User instruction in the same text box (`agent/input_split.py`)
The web UI keeps one text box. The orchestrator inspects only the first and last 3 sentences and trims inward while a
sentence looks like an instruction (imperative / request verb, mention of the image or the task, second person, language
different from the Arabic body); it stops at the first article-like sentence (reporting verb, quotation, long Arabic
sentence) and never touches the middle, so the article is an exact slice of the input and tool outputs do not depend on
where the instruction was. A sentence with an injection pattern is never taken as an instruction (it stays in the article
and is quarantined). Borderline split -> the user is asked (both parts shown) before any tool runs; without a connected
human the API answers 409 `input_split_uncertain` (nothing guessed). `input_split.llm_confirm_edges: true` lets the LLM
label the borderline edge sentences first. API callers can send the instruction in the `instruction` field instead.

Prompt flow: the orchestrator holds the instruction once (`Run.instruction`) and builds a role-fitted USER message per agent
(`agent/prompting.py`): text = instruction + delimited article excerpt; image = instruction + image file reference;
fusion = instruction + compact structured results (no raw article); synthesis = instruction + tool data. The instruction is
never in a system prompt or in tool arguments. Language gate (Arabic-script ratio) and injection scan run on the article only;
a non-Arabic article gives a warning, not a refusal.

Token budget: per-agent usage is in `meta.trace.tokens_par_agent`. Savings: compact tool results fed back to the LLM
(`{ok, routing values}` instead of full payloads), tool descriptions cut to their first sentence, shorter prompts,
`max_steps` 8 -> 4, image tools not offered without an image, summary truncated for the synthesis only.
`llm_tool_rounds: false` code-calls the fixed tools and keeps only the synthesis call (compare with `eval/compare_modes.py`).

Output: `parcours_decision` (first key) = verdict, instruction, language, tools run (by whom, why, status), scores,
alerts, guard vetoes, short synthesis.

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
