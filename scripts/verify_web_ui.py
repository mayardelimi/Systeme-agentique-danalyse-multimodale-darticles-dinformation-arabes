"""Playwright E2E UI verification against live FastAPI + MCP + Groq backend."""
import csv
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "phase5_frontend"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _ in range(30):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2) as r:
            if r.status == 200:
                break
    except Exception:
        time.sleep(1)

muni_csv = ROOT.parent / "datasets" / "munichus" / "MUNIChus_Complete_Package" / "MUNIChus_Arabic_Pilot_300_Annotated_Claude.csv"
art = next(r for r in csv.DictReader(open(muni_csv, encoding="utf-8-sig")) if r["article_id"] == "AR00611")
img_path = ROOT.parent / "datasets" / "munichus" / "MUNIChus_Complete_Package" / "Visual_Gallery" / "images" / "train_00726.jpg"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 950})
    page.goto("http://127.0.0.1:8000", wait_until="networkidle")
    page.wait_for_function("document.getElementById('health-text').textContent.includes('MCP prêt')", timeout=30000)

    page.fill("#title", art["title"])
    page.fill("#content", art["content"])
    page.fill("#source", "MUNIChus")
    page.select_option("#mode", "multi")
    page.set_input_files("#image", str(img_path))

    page.click("#submit-btn")
    page.wait_for_selector("#dashboard:not(.hidden)", timeout=180000)

    print("Health:", page.text_content("#health-text"))
    print("Text cat:", page.text_content("#text-cat-badge"), page.text_content("#text-conf-val"))
    print("Image cat:", page.text_content("#img-cat-badge"), "|", page.text_content("#img-desc"))
    print("Coherence:", page.text_content("#coh-badge"), "| CLIP:", page.text_content("#clip-score-val"))
    print("Alerts count:", page.locator("#alert-list li").count())
    print("Synth preview:", (page.text_content("#synth-text") or "")[:150])

    page.screenshot(path=str(OUT_DIR / "screenshot_dashboard.png"), full_page=True)
    page.click("details summary")
    page.wait_for_timeout(300)
    page.screenshot(path=str(OUT_DIR / "screenshot_technical_json.png"), full_page=True)
    browser.close()

print("Playwright E2E UI verification & screenshots complete!")
