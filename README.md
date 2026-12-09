# Système agentique d'analyse multimodale d'articles d'information arabes

MCP server (deterministic tools + local models) and a multi-agent LLM client that analyse an Arabic news article
(text + image + metadata): text classification, keywords / entities / summary, image category + caption,
multilingual CLIP text-image similarity, coherence decision with alerts, and a final **French JSON**.
Design details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Image data: [`docs/IMAGE_DATASET.md`](docs/IMAGE_DATASET.md).

## Verification status (read this first)
| Item | Status |
|---|---|
| Coherence logic, image loading/errors, cosine, fusion, guards, tracing, agent workflow (multi / single / deterministic), calibration algorithm | **Executed** (67 unittest tests, 8 skipped, 0 failed) with **test doubles** for CLIP/BLIP/classifier/LLM |
| Real MCP stdio, real CLIP / BLIP, trained classifier, CAMeL NER, Gemini, Pydantic validation, `eval/*.py` scripts | **Not executed** by the author of this patch (not installable offline). Code is written; run the commands below |
| Coherence thresholds | Chosen from dev precision/recall curves (`scripts/run_threshold_justification.py`, low 0.2324 / high 0.2394), still flagged provisional: 58 dev pairs, labels not human-verified |

## 1. Install
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                      # local Ollama needs no API key; set OLLAMA_API_BASE if non-default
python scripts/download_models.py                         # downloads CLIP + multilingual text tower + BLIP (~1.5 GB) and checks Arabic alignment
```
### Local LLM (Ollama + Gemma)
```powershell
winget install -e --id Ollama.Ollama   # or download from https://ollama.com
ollama serve                           # starts local API on http://localhost:11434
ollama pull gemma2:2b                  # Q4_K_M (~1.6 GB), fits 8 GB RAM alongside CLIP/BLIP
```
`agent/config.yaml` defaults to `model: "ollama_chat/gemma2:2b"` (`api_base: "http://localhost:11434"`). Models that do not support native tool-calling in Ollama automatically use structured JSON prompt-based tool selection in `agent/llm.py`.
Both `mcp>=2.0` (`MCPServer`) and `mcp<2.0` (`FastMCP`) are supported by `server/server.py`.
Server models for the Arabic text pipeline (`server/models/tfidf_svc.joblib`, `server/models/keyword_idf.joblib`) and `data/corpus.json`
can be built from SANAD (`saned.zip` or extracted folder):
```bash
python builders/build_corpus.py --sanad path/to/saned.zip   # writes data/corpus.json + data/splits/*.csv
python builders/build_keyword_idf.py                        # writes server/models/keyword_idf.joblib (train split only)
python builders/train_classifier.py                         # writes server/models/tfidf_svc.joblib (train split only)
```
Dataset and model paths are configurable via `.env` / environment variables (`DATA_DIR`, `CORPUS_PATH`, `MUNICHUS_DIR`, `CLASSIFIER_PATH`, `KEYWORD_IDF_PATH`).
CAMeL NER data: `camel_data -i ner-arabert` (optional; without it `entities` is `null` + a warning).

## 2. Run
```bash
npx @modelcontextprotocol/inspector python server/server.py      # check the server alone (10 tools)
python agent/client.py --article sanad_000006                    # multi-agent (default mode in agent/config.yaml)
python agent/client.py --article sanad_000006 --mode single      # single-agent baseline
python agent/client.py --article AR00611 --mode deterministic    # MUNIChus article (with MUNICHUS_DIR set)
python agent/client.py --article sanad_000006 --image path/to/photo.jpg    # override the image
python agent/client.py --text-file art.txt --title "العنوان" --image photo.jpg --out result.json
python agent/client.py "free-form question"                      # legacy single loop
uvicorn web.app:app --host 127.0.0.1 --port 8000                 # web dashboard (http://127.0.0.1:8000)
```
Change LLM = change `model:` in `agent/config.yaml` (server untouched). Traces (tool, latency, tokens, no secrets): `eval/trace.jsonl`.
Without API key the run falls back to deterministic mode and reports it in `alertes`.

### Output (French keys)
`article, pretraitement, categorie_texte{categorie, confiance, top3, faible_confiance}, analyse_texte{mots_cles, entites, resume},
analyse_image{description, description_langue, categorie_visuelle, confiance, top3, generique}, coherence{similarite_clip,
compatibilite_categories, statut, explication, regle, seuils}, synthese, alertes[], meta{mode, trace, schema_valide, ...}`.
`statut` ∈ `coherence_elevee | coherence_faible | indeterminee`. Missing data = `null` / `[]` + an alert, never invented.
When the image contradicts the text, `alertes` contains the inconsistency and the synthesis is text-only.

## 3. Tests
```bash
python -m unittest discover -s tests -t . -v        # or: pytest tests
RUN_MODEL_TESTS=1 python -m unittest tests.test_models_real -v    # opt-in, real CLIP/BLIP (downloads models)
```
`tests/test_mcp_integration.py` starts the real server (needs `mcp`). Doubles used by the other tests are in `tests/support.py`.

## 4. Evaluation (needs real data; separate from unit tests)
```bash
python eval/eval_classification.py                 # macro-F1 on the SANAD test split
python eval/calibrate_thresholds.py                # PR curves on dev pairs -> thresholds (see docs/IMAGE_DATASET.md)
python eval/eval_coherence.py                      # alert precision/recall on test pairs
python eval/eval_agent.py --pairs-split test --modes multi single   # JSON-valid rate, tool-call rate, latency, tokens
```

Mode comparison (deterministic / single / multi / multi_lean): `python eval/compare_modes.py --split test`
(add `--with-instruction` to give every run a user instruction; `--offline` only checks the harness with test doubles).
Report in `reports/mode_comparison/`.

## 5. MCP tools (server independent of the LLM)
| Tool | Purpose |
|---|---|
| `ping`, `get_article` | health; article by id (image path resolved under `data/images/`) |
| `preprocess_text`, `classify_text`, `analyze_text` | unchanged: Arabic normalisation, TF-IDF+LinearSVC (7 SANAD classes), keywords / NER / TextRank |
| `analyze_image`, `classify_image` | zero-shot CLIP category + confidence, optional BLIP caption (English) |
| `calculate_similarity` | cosine similarity title/summary ↔ image (multilingual CLIP space) |
| `check_coherence` | decision rule with compatibility table and configurable thresholds |
| `fuse_results` | assembles the final JSON from tool outputs (+ deterministic draft synthesis) |
Error contract: `{error, message, retryable}`. Image errors: `image_not_found, unsupported_image_format, image_decode_failed,
image_too_large, url_not_allowed, model_unavailable`. Remote URLs are refused unless `ALLOW_IMAGE_URLS=1`.

Rebuild text artefacts: `python builders/build_corpus.py` (writes `data/corpus.json`), `python builders/build_keyword_idf.py`
(writes `server/models/keyword_idf.joblib`), then train with `notebooks/train_tfidf_svc.ipynb`.

## 6. Add images later
Follow [`docs/IMAGE_DATASET.md`](docs/IMAGE_DATASET.md): put licensed files in `data/images/<category>/`, list pairs in
`data/image_pairs.csv` (`coherent / incoherent / generic`, `dev / test`), then run section 4.

## 7. Known limitations
* Thresholds `0.2324 / 0.2394` come from dev P/R curves on 58 MUNIChus pairs whose "coherent" labels are not human-verified: still provisional.
* The Arabic quality of `clip-ViT-B-32-multilingual-v1` is not verified here (`scripts/download_models.py` runs a sanity check only); dialects untested.
* Captions are English; the French synthesis relies on the LLM wording (guarded, never trusted for facts).
* CLIP measures semantic alignment, not truth; generic images (portrait/logo/archive) stay `indeterminee`.
* `sentence-transformers` with `transformers==5.x` compatibility is unverified. First image call loads models (tens of seconds on CPU).
* `server/stubs.py` is empty and unused. Gemini tool-calling through LiteLLM with the cleaned schemas was not run live.
