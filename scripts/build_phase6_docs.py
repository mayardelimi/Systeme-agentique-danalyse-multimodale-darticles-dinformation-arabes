"""Build Phase 6 academic report (.docx), presentation (.pptx), and demonstration guide (.md)."""
import csv
import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches as PInches, Pt as PPt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "phase6_final"


def build_demo_md():
    demo = json.loads((OUT / "demo_examples.json").read_text(encoding="utf-8"))
    coh = demo.get("1_coherent_matched", {})
    mis = demo.get("2_contradictory_mismatch", {})
    lines = [
        "# Phase 6: Reproducible System Demonstration Instructions",
        "",
        "## 1. Launch Backend & Web Interface",
        "```powershell",
        "cd c:\\Users\\TOSHIBA\\Downloads\\allmlci\\Systeme-agentique-danalyse-multimodale-darticles-dinformation-arabes",
        ".\\.venv\\Scripts\\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000",
        "```",
        "Open `http://127.0.0.1:8000` in your browser and confirm the top-right indicator displays `MCP prêt (10 outils) · groq/openai/gpt-oss-20b`.",
        "",
        "## 2. Verified Coherent Example (`AR01343` + `train_02047.jpg`)",
        f"- **Text category**: `{(coh.get('categorie_texte') or {}).get('categorie')}` (confidence `{(coh.get('categorie_texte') or {}).get('confiance')}`)",
        f"- **Image category**: `{(coh.get('analyse_image') or {}).get('categorie_visuelle')}` | **BLIP caption**: `{(coh.get('analyse_image') or {}).get('description')}`",
        f"- **CLIP similarity**: `{(coh.get('coherence') or {}).get('similarite_clip')}` | **Status**: `{(coh.get('coherence') or {}).get('statut')}`",
        f"- **Synthesis**: {coh.get('synthese', '')}",
        "",
        "## 3. Verified Contradictory Example (`AR00696` + `train_01034.jpg`)",
        f"- **Text category**: `{(mis.get('categorie_texte') or {}).get('categorie')}` (confidence `{(mis.get('categorie_texte') or {}).get('confiance')}`)",
        f"- **Image category**: `{(mis.get('analyse_image') or {}).get('categorie_visuelle')}` | **BLIP caption**: `{(mis.get('analyse_image') or {}).get('description')}`",
        f"- **CLIP similarity**: `{(mis.get('coherence') or {}).get('similarite_clip')}` | **Status**: `{(mis.get('coherence') or {}).get('statut')}`",
        f"- **Alerts**: {mis.get('alertes', [])}",
        f"- **Synthesis (text-only)**: {mis.get('synthese', '')}",
    ]
    (OUT / "demonstration_instructions.md").write_text("\n".join(lines), encoding="utf-8")


def build_docx():
    doc = Document()
    doc.add_heading("Système agentique d'analyse multimodale d'articles d'information arabes", 0)
    doc.add_paragraph("Master 2 SDIA — Rapport Académique Final (Phases 1 à 6)")

    sections = [
        ("1. Introduction and Motivation",
         "Arabic digital journalism increasingly combines long-form text with editorial photography, yet automated news analysis pipelines often process text and images independently or blindly trust attached images. When an article is paired with an unrelated, archive, or contradictory image, naive multimodal fusion introduces factual hallucinations. This project implements a Model Context Protocol (MCP) multi-agent architecture that decouples deterministic local NLP/vision tools from LLM orchestration and enforces strict text-image coherence verification."),
        ("2. Problem Statement and Objectives",
         "The objective is to build an end-to-end system that: (1) classifies Arabic news articles into seven thematic categories; (2) extracts keywords, named entities, and extractive summaries; (3) captions and classifies associated images; (4) measures cross-modal semantic alignment using multilingual CLIP and category compatibility rules; (5) emits explicit inconsistency alerts when text and image disagree; and (6) produces a Pydantic-validated structured French JSON report and dark-mode web dashboard."),
        ("3. Related Work and Theoretical Background",
         "The system builds on established pretrained and statistical components: SANAD (Arabic news classification benchmark, 7 classes), TF-IDF word/character n-grams with Calibrated LinearSVC (Platt scaling), TextRank extractive summarization (PageRank on sentence TF-IDF cosine graphs), BLIP (Salesforce/blip-image-captioning-base) for English visual captioning, CLIP (clip-ViT-B-32) and distilled multilingual CLIP (sentence-transformers/clip-ViT-B-32-multilingual-v1) for shared 512-d cross-modal cosine similarity, and the Model Context Protocol (MCP Python SDK 2.x) for provider-independent tool execution."),
        ("4. Dataset Description and Preparation",
         "Three datasets were audited and prepared without modifying original archives:\n"
         "• SANAD (45,500 raw .txt files -> 45,080 cleaned articles across 7 classes: train=39,676, val=4,404, test=1,000).\n"
         "• MUNIChus Arabic (2,289 unique articles; 6,118 readable JPEG image instances; 300 pilot articles with Claude AI-generated category labels—explicitly treated as unverified—and 0 human-verified coherence labels). Disjoint splits were constructed with 0 cross-split article or image SHA-256 overlap.\n"
         "• AMINA (MohamedZayton/AMINA: 1,927,240 rows across 8 newspapers: BBC, CNN, RT, Youm7, Hespress, Elspahe, ElRai, ElSharq; 91,068 intra-source duplicates; 0 local image binaries). A 4,000-article stratified, deduplicated external evaluation sample (800 dev / 3,200 test) was prepared."),
        ("5. Proposed Multi-Agent Architecture",
         "A deterministic Python orchestrator (agent/agent.py) coordinates three specialized LLM-guided agents (Text Agent, Image Agent, Fusion Agent) over an MCP stdio server (server/server.py) exposing 10 deterministic/local-model tools. Sensitive and large arguments (article body, image paths, similarity scores) are system-bound via Run.bindings(), preventing LLM copy errors and prompt injection. An automatic ensure() fallback completes any tool skipped by the LLM, and tool_loop catches LLM API failures to degrade gracefully to deterministic execution."),
        ("6. Implementation and Technologies",
         "• Backend & MCP: Python 3.13, mcp 2.3.0 (MCPServer), FastAPI, Uvicorn, Pydantic v2.\n"
         "• LLM Orchestration: LiteLLM with Groq (openai/gpt-oss-20b) and local Ollama fallback support.\n"
         "• Arabic Text & Vision: scikit-learn TF-IDF + Calibrated LinearSVC, sentence-transformers CLIP, Hugging Face transformers BLIP.\n"
         "• Frontend: Dark-mode HTML/CSS/JS dashboard with Arabic RTL input support and real-time MCP health monitoring."),
        ("7. Experimental Methodology",
         "We separated evaluation by dataset and ground-truth provenance: (a) SANAD held-out test split (n=1,000) for in-domain classification; (b) AMINA mapped test articles (n=2,063) for cross-newspaper text generalization; (c) MUNIChus agentic E2E runs (n=20) and AMINA E2E runs (n=16) with Groq; (d) Phase 3 CLIP threshold calibration on disjoint MUNIChus dev (n=70) and test (n=70) pairs using original_unverified vs. constructed_mismatch pairs; (e) Phase 4 failure/security tests (12 scenarios); and (f) Phase 6 live HTTP validation (8 scenarios)."),
        ("8. Results and Comparative Evaluation",
         "• In-domain SANAD test macro-F1: 0.989 (n=1,000).\n"
         "• External AMINA test generalization (n=2,063): Accuracy=0.6554, Macro-F1=0.5553. Strongest on sport (F1=0.9528) and culture (F1=0.7663); weakest on technology (0.4715) and finance (0.5446, recall=0.3808), with politics acting as a high-recall sink (R=0.8593, P=0.4213).\n"
         "• Phase 3 Calibration (TEST, n=70): Provisional thresholds (0.18/0.27) yielded Contra F1=0.6567 and Coh F1=0.0000 (54.3% indeterminate). Candidate band (0.20/0.24) achieved Contra F1=0.6765 and Coh F1=0.3256 (0.875 precision) while preserving an uncertainty band.\n"
         "• Phase 4 Failure/Security: 12/12 scenarios passed post-hardening; 52/53 unit+MCP tests passed.\n"
         "• Phase 6 Live Web Validation: 8/8 scenarios succeeded (HTTP 200 with schema_valide=True on coherent, contradictory, generic, missing-image, and AMINA articles; HTTP 400 on invalid image and short text)."),
        ("9. Discussion and Limitations",
         "1. Absence of human-verified coherence ground truth: original MUNIChus pairs are unverified, so production coherence.yaml remains provisional.\n"
         "2. Domain shift in Arabic news classification: SANAD's 0.989 F1 drops to 0.5553 on external AMINA newspapers due to editorial style and taxonomy differences.\n"
         "3. Groq free-tier 8,000 TPM limit caused RateLimitError under rapid batch runs (mitigated by Phase 4 deterministic fallback).\n"
         "4. CAMeL NER data is optional and not installed locally, so entities are reported as null with an explicit alert."),
        ("10. Conclusion and Future Work",
         "The MCP multi-agent system successfully integrates Arabic NLP, BLIP, multilingual CLIP, and Groq LLM orchestration into a resilient, verifiable web application. Future work includes completing human coherence annotation on annotation_template.csv, applying calibrated thresholds once verified, installing CAMeL NER models, and domain-adapting the text classifier on multi-source AMINA training splits."),
    ]
    for title, body in sections:
        doc.add_heading(title, level=1)
        for para in body.split("\n"):
            doc.add_paragraph(para)

    figs = [
        ("Figure 1: System Architecture", OUT / "architecture_diagram.png"),
        ("Figure 2: AMINA External Text Classification Confusion Matrix", ROOT / "reports" / "phase2_evaluation" / "confusion_matrix.png"),
        ("Figure 3: DEV CLIP Similarity Distributions", ROOT / "reports" / "phase3_calibration" / "similarity_distributions.png"),
        ("Figure 4: Provisional vs. Calibrated Confusion Matrices (TEST)", ROOT / "reports" / "phase3_calibration" / "confusion_matrices.png"),
        ("Figure 5: Live Web Application Dashboard", ROOT / "reports" / "phase5_frontend" / "screenshot_dashboard.png"),
    ]
    doc.add_heading("Figures", level=1)
    for cap, path in figs:
        if path.is_file():
            doc.add_paragraph(cap)
            doc.add_picture(str(path), width=Inches(6.0))

    doc.save(OUT / "final_academic_report.docx")


def build_pptx():
    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)
    blank = prs.slide_layouts[6]

    def add_slide(title_txt, bullets, img_path=None):
        s = prs.slides.add_slide(blank)
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = RGBColor(10, 16, 32)

        tb = s.shapes.add_textbox(PInches(0.6), PInches(0.35), PInches(12.1), PInches(0.8))
        p = tb.text_frame.paragraphs[0]
        p.text = title_txt
        p.font.size = PPt(26)
        p.font.bold = True
        p.font.color.rgb = RGBColor(230, 237, 248)

        w_txt = PInches(6.0) if img_path and img_path.is_file() else PInches(12.0)
        bt = s.shapes.add_textbox(PInches(0.6), PInches(1.25), w_txt, PInches(5.8))
        tf = bt.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = f"• {b}"
            para.font.size = PPt(16)
            para.font.color.rgb = RGBColor(203, 213, 225)
            para.space_after = PPt(10)

        if img_path and img_path.is_file():
            s.shapes.add_picture(str(img_path), PInches(6.8), PInches(1.35), width=PInches(5.9))

    slides = [
        ("Système agentique d'analyse multimodale d'articles arabes", ["Master 2 SDIA — Soutenance Finale", "Architecture MCP multi-agents, NLP arabe (SANAD), Vision (BLIP/CLIP) et LLM (Groq)", "Détection d'incohérences texte–image et synthèse factuelle en français"], OUT / "architecture_diagram.png"),
        ("1. Problématique et Motivation", ["Les articles d'information combinent texte arabe et photographies éditoriales.", "Risque d'hallucination si une image générique ou contradictoire est traitée comme preuve.", "Besoin d'une orchestration contrôlée, modulaire et indépendante du fournisseur LLM."], None),
        ("2. Objectifs du Projet", ["Classifier les articles arabes en 7 catégories (SANAD).", "Extraire mots-clés, entités nommées et résumé extractif (TextRank).", "Analyser l'image (BLIP + CLIP zéro-shot) et la similarité multilingue.", "Détecter les contradictions, exclure les images non fiables et produire un JSON validé."], None),
        ("3. Sélection et Audit des Datasets", ["SANAD : 45 080 articles nettoyés (7 classes), train=39 676 / val=4 404 / test=1 000.", "MUNIChus Arabic : 2 289 articles, 6 118 images JPEG valides, 0 chevauchement dev/test.", "AMINA : 1 927 240 articles (8 journaux), 0 binaire image local — utilisé pour l'évaluation externe texte."], None),
        ("4. Architecture Multi-Agents & MCP", ["Serveur MCP stdio (10 outils déterministes et modèles locaux).", "Orchestrateur Python + 3 agents spécialisés (Texte, Image, Fusion).", "Sécurité : liaison système des arguments, détection d'injection (texte & légende), schéma Pydantic."], OUT / "architecture_diagram.png"),
        ("5. Technologies et Implémentation", ["Backend : Python 3.13, mcp 2.3.0, FastAPI, Uvicorn, Pydantic v2.", "LLM : LiteLLM + Groq (openai/gpt-oss-20b) avec repli déterministe.", "NLP & Vision : TF-IDF + LinearSVC calibré, CLIP ViT-B-32 multilingue, BLIP.", "Frontend : Dashboard sombre RTL (HTML/CSS/JS)."], None),
        ("6. Résultats : Classification & Généralisation", ["SANAD test (n=1 000) : Macro-F1 = 0,989.", "AMINA externe (n=2 063, 8 journaux) : Accuracy = 0,6554, Macro-F1 = 0,5553.", "Forte généralisation sur sport (F1=0,9528) et culture (0,7663) ; dérive de domaine sur finance/tech."], ROOT / "reports" / "phase2_evaluation" / "confusion_matrix.png"),
        ("7. Résultats : Calibration CLIP & Cohérence", ["Distribution DEV : paires originales (moy. 0,2497) vs contradictions construites (moy. 0,2090).", "Seuils provisoires (0,18/0,27) : Coh F1 = 0,000 sur TEST.", "Bande candidate (0,20/0,24) : Contra F1 = 0,6765, Coh F1 = 0,3256 (précision 0,875)."], ROOT / "reports" / "phase3_calibration" / "similarity_distributions.png"),
        ("8. Démonstration Web & Validation Finale", ["8/8 scénarios en direct validés sur http://127.0.0.1:8000.", "Cohérent (AR01343) : finance/finance, CLIP=0,2922 -> coherence_elevee.", "Contradictoire (AR00696) : politics/sports, CLIP=0,2173 -> coherence_faible + alerte."], ROOT / "reports" / "phase5_frontend" / "screenshot_dashboard.png"),
        ("9. Limites, Conclusion et Perspectives", ["Limites : 0 annotation humaine de cohérence, limite TPM Groq (8K), NER CAMeL optionnel.", "Conclusion : système complet, résilient (12/12 scénarios d'erreur/sécurité) et reproductible.", "Perspectives : annotation humaine, calibration finale des seuils et adaptation de domaine AMINA."], None),
    ]
    for t, b, im in slides:
        add_slide(t, b, im)

    prs.save(OUT / "final_presentation.pptx")


if __name__ == "__main__":
    build_demo_md()
    build_docx()
    build_pptx()
    print("Built demonstration_instructions.md, final_academic_report.docx, and final_presentation.pptx!")
