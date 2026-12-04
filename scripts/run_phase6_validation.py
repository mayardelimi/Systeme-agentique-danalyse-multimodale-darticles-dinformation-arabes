"""PHASE 6: Final End-to-End Validation against live Web/MCP/Groq backend & result aggregation.

Executes real HTTP requests against http://127.0.0.1:8000/api/analyze for:
  1. Coherent matched article + image (AR01343 + train_02047.jpg)
  2. Contradictory article + image (AR00696 + train_01034.jpg)
  3. Generic image (AR00319 + train_00335.jpg)
  4. Missing image (text-only)
  5. Invalid image upload (.txt -> HTTP 400)
  6. Empty / too-short article (HTTP 400)
  7. External AMINA newspapers (BBC + Youm7)

Saves:
  - reports/phase6_final/final_validation_runs.csv
  - reports/phase6_final/final_results.csv
  - reports/phase6_final/architecture_diagram.mmd
  - reports/phase6_final/architecture_diagram.png
  - reports/phase6_final/final_validation_report.md
"""
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "phase6_final"
IMG_CACHE = ROOT.parent / "datasets" / "munichus_test_cache"
AUDIT_DIR = ROOT / "reports" / "dataset_audit"

BASE_URL = "http://127.0.0.1:8000"


def post_analyze(title, content, source="Phase6", mode="multi", image_path=None, filename_override=None):
    data = {"title": title, "content": content, "source": source, "mode": mode}
    for attempt in range(3):
        files = None
        fh = None
        try:
            if image_path is not None:
                fh = open(image_path, "rb")
                fname = filename_override or Path(image_path).name
                files = {"image": (fname, fh, "application/octet-stream")}
            r = requests.post(f"{BASE_URL}/api/analyze", data=data, files=files, timeout=180)
            try:
                body = r.json()
            except Exception:
                body = {"raw": r.text}
            if r.status_code == 200 and "RateLimitError" in str(body.get("alertes", [])) and attempt < 2:
                time.sleep(35)
                continue
            return r.status_code, body
        finally:
            if fh is not None:
                fh.close()
    return r.status_code, body


def draw_architecture_diagram(out_png: Path, out_mmd: Path):
    mmd = """flowchart LR
    UI["Web UI (Dark Mode RTL)\\nindex.html + app.js"] -->|"POST /api/analyze"| API["FastAPI Backend (web/app.py)"]
    API -->|"analyze_article()"| ORCH["Orchestrator (agent/agent.py)\\nGuards + Pydantic Schema"]
    ORCH -->|"Text Agent (Groq)"| MCP["MCP Server (stdio, FastMCP/MCPServer)"]
    ORCH -->|"Image Agent (Groq)"| MCP
    ORCH -->|"Fusion Agent (Groq)"| MCP
    MCP --> T1["SANAD TF-IDF + SVC\\nKeywords + TextRank"]
    MCP --> T2["BLIP Captioning +\\nCLIP Zero-Shot & Similarity"]
    MCP --> T3["Coherence Table +\\nThresholds + Fuse Results"]"""
    out_mmd.write_text(mmd, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    ax.set_facecolor("#0b1220")
    fig.patch.set_facecolor("#0b1220")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#111d35", ec="#3b82f6"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.64, title, color="#f8fafc", fontsize=9.5, fontweight="bold", ha="center", va="center")
        ax.text(x + w / 2, y + h * 0.28, sub, color="#93c5fd", fontsize=7.8, ha="center", va="center")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#60a5fa", lw=1.6))

    box(0.3, 2.0, 2.0, 1.2, "Web Frontend", "Dark RTL Dashboard\nPOST /api/analyze", fc="#0f172a")
    box(2.8, 2.0, 2.1, 1.2, "FastAPI Server", "web/app.py\nLifespan MCP Session", fc="#0f172a")
    box(5.4, 2.0, 2.4, 1.2, "Multi-Agent Orchestrator", "Text / Image / Fusion\nGroq + Guards + Schema", fc="#172554", ec="#60a5fa")
    box(8.3, 3.6, 2.4, 1.1, "Text MCP Tools", "SANAD TF-IDF+SVC\nKeywords + TextRank", fc="#111d35", ec="#22c55e")
    box(8.3, 2.05, 2.4, 1.1, "Vision MCP Tools", "BLIP Captioning\nCLIP Zero-Shot + Sim", fc="#111d35", ec="#22c55e")
    box(8.3, 0.5, 2.4, 1.1, "Coherence & Fusion", "Compatibility Table\nThresholds + JSON", fc="#111d35", ec="#f59e0b")

    arrow(2.42, 2.6, 2.7, 2.6)
    arrow(5.02, 2.6, 5.3, 2.6)
    arrow(7.92, 2.9, 8.2, 4.1)
    arrow(7.92, 2.6, 8.2, 2.6)
    arrow(7.92, 2.3, 8.2, 1.05)

    ax.text(5.5, 4.9, "Système agentique d'analyse multimodale d'articles d'information arabes", color="#e2e8f0", fontsize=12, fontweight="bold", ha="center")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Check health
    h = requests.get(f"{BASE_URL}/api/health", timeout=5).json()
    print("Server health:", h.get("status"), "tools:", len(h.get("mcp_tools", [])))

    muni = {r["article_id"]: r for r in csv.DictReader(open(AUDIT_DIR / "unified_munichus.csv", encoding="utf-8-sig"))}
    amina_rows = list(csv.DictReader(open(AUDIT_DIR / "unified_amina.csv", encoding="utf-8-sig")))
    bbc_art = next(r for r in amina_rows if r["source"] == "BBC" and r["category_common"] == "politics")
    youm7_art = next(r for r in amina_rows if r["source"] == "Youm7" and r["category_common"] == "sport")

    bad_img = OUT_DIR / "_tmp_bad.txt"
    bad_img.write_text("not an image", encoding="utf-8")

    scenarios = [
        ("1_coherent_matched", muni["AR01343"]["title"], muni["AR01343"]["content"], "MUNIChus", "multi", IMG_CACHE / "images/train_02047.jpg", None),
        ("2_contradictory_mismatch", muni["AR00696"]["title"], muni["AR00696"]["content"], "MUNIChus", "multi", IMG_CACHE / "images/train_01034.jpg", None),
        ("3_generic_image", muni["AR00319"]["title"], muni["AR00319"]["content"], "MUNIChus", "multi", IMG_CACHE / "images/train_00335.jpg", None),
        ("4_missing_image", muni["AR01343"]["title"], muni["AR01343"]["content"], "MUNIChus", "multi", None, None),
        ("5_invalid_image", muni["AR01343"]["title"], muni["AR01343"]["content"], "MUNIChus", "deterministic", bad_img, "bad.txt"),
        ("6_empty_article", "عنوان", "قصير", "Test", "deterministic", None, None),
        ("7_amina_bbc_politics", bbc_art["title"], bbc_art["content"], "AMINA-BBC", "multi", None, None),
        ("8_amina_youm7_sport", youm7_art["title"], youm7_art["content"], "AMINA-Youm7", "multi", None, None),
    ]

    val_rows = []
    demo_examples = {}
    for idx, (name, title, content, src, mode, img, fn_ovr) in enumerate(scenarios, 1):
        t0 = time.perf_counter()
        code, body = post_analyze(title, content, src, mode, img, fn_ovr)
        lat_ms = round((time.perf_counter() - t0) * 1000, 1)
        coh = (body.get("coherence") or {}).get("statut") if isinstance(body, dict) else ""
        sim = (body.get("coherence") or {}).get("similarite_clip") if isinstance(body, dict) else ""
        cat = (body.get("categorie_texte") or {}).get("categorie") if isinstance(body, dict) else ""
        vcat = (body.get("analyse_image") or {}).get("categorie_visuelle") if isinstance(body, dict) else ""
        schema_ok = (body.get("meta") or {}).get("schema_valide") if isinstance(body, dict) else False
        alertes = body.get("alertes", []) if isinstance(body, dict) else []
        val_rows.append({
            "scenario": name,
            "http_status": code,
            "schema_valid": bool(schema_ok),
            "text_category": cat,
            "visual_category": vcat,
            "clip_similarity": sim,
            "coherence_status": coh,
            "alerts_count": len(alertes),
            "latency_ms": lat_ms,
            "detail_or_error": body.get("detail") or body.get("error") or "",
        })
        if name in ("1_coherent_matched", "2_contradictory_mismatch"):
            demo_examples[name] = body
        print(f"  [{idx}/{len(scenarios)}] {name}: HTTP={code} schema={schema_ok} txt={cat} vis={vcat} sim={sim} coh={coh} lat={lat_ms}ms")
        if mode == "multi" and idx < len(scenarios):
            time.sleep(15)

    if bad_img.exists():
        bad_img.unlink()

    with open(OUT_DIR / "final_validation_runs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(val_rows[0].keys()))
        w.writeheader()
        w.writerows(val_rows)
    (OUT_DIR / "demo_examples.json").write_text(json.dumps(demo_examples, ensure_ascii=False, indent=2), encoding="utf-8")

    # Aggregate final_results.csv from Phases 1-5
    summary_rows = [
        {"phase": "Phase 1 (SANAD)", "experiment": "SANAD held-out test classification", "dataset": "SANAD", "n": 1000, "metric": "macro_f1", "value": 0.989, "notes": "Trained on train split only (39,676)"},
        {"phase": "Phase 2 (Text)", "experiment": "AMINA external generalization (all mapped test)", "dataset": "AMINA", "n": 2063, "metric": "macro_f1", "value": 0.5553, "notes": "acc=0.6554 across 8 newspapers"},
        {"phase": "Phase 2 (Agentic)", "experiment": "MUNIChus E2E multi-mode (Groq)", "dataset": "MUNIChus", "n": 20, "metric": "json_valid_rate", "value": 1.0, "notes": "5/20 hit Groq 8K TPM at synthesis; fallback succeeded"},
        {"phase": "Phase 2 (Agentic)", "experiment": "AMINA E2E multi-mode (Groq)", "dataset": "AMINA", "n": 16, "metric": "json_valid_rate", "value": 0.5, "notes": "8/16 hit pre-Phase4 RateLimitError in tool_loop"},
        {"phase": "Phase 3 (Calibration)", "experiment": "Provisional thresholds (0.18/0.27) on TEST", "dataset": "MUNIChus", "n": 70, "metric": "contra_f1 / coh_f1", "value": "0.6567 / 0.0000", "notes": "original_unverified + constructed_mismatch"},
        {"phase": "Phase 3 (Calibration)", "experiment": "Candidate band (0.20/0.24) on TEST", "dataset": "MUNIChus", "n": 70, "metric": "contra_f1 / coh_f1", "value": "0.6765 / 0.3256", "notes": "Not applied to production; awaits human labels"},
        {"phase": "Phase 4 (Workflow)", "experiment": "Failure & security scenarios (post-fix)", "dataset": "Synthetic+MCP", "n": 12, "metric": "pass_rate", "value": 1.0, "notes": "12/12 passed; 52/53 unit+MCP tests passed"},
        {"phase": "Phase 5 (Frontend)", "experiment": "FastAPI + Playwright E2E on AR00611", "dataset": "MUNIChus", "n": 1, "metric": "e2e_pass", "value": 1.0, "notes": "All 5 dashboard sections + structured JSON verified"},
    ]
    with open(OUT_DIR / "final_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    draw_architecture_diagram(OUT_DIR / "architecture_diagram.png", OUT_DIR / "architecture_diagram.mmd")

    md = [
        "# Phase 6: Final System Validation Report",
        "",
        "## Live End-to-End Validation Scenarios (`http://127.0.0.1:8000/api/analyze`)",
        "| Scenario | HTTP | Schema Valid | Text Cat | Visual Cat | CLIP Sim | Coherence | Alerts | Latency (ms) |",
        "|---|---:|---|---|---|---:|---|---:|---:|",
    ]
    for r in val_rows:
        md.append(f"| {r['scenario']} | {r['http_status']} | {r['schema_valid']} | {r['text_category']} | {r['visual_category']} | {r['clip_similarity']} | {r['coherence_status']} | {r['alerts_count']} | {r['latency_ms']} |")
    (OUT_DIR / "final_validation_report.md").write_text("\n".join(md), encoding="utf-8")
    print("Phase 6 live validation & artifacts complete ->", OUT_DIR)


if __name__ == "__main__":
    main()
