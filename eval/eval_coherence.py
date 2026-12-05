"""Evaluate the coherence decision on the TEST pairs (split=test in data/image_pairs.csv), with the
thresholds currently in server/config/coherence.yaml (calibrate them on split=dev first).
    python eval/eval_coherence.py [--mode deterministic|multi|single]
Reports precision/recall of the incoherence alert, a 3-class confusion table and failure examples.
Needs: trained classifier, data/corpus.json, real images, mcp + CLIP/BLIP models installed."""
import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from agent.agent import analyze_article  # noqa: E402
from agent.client import Session, load_cfg, make_llm  # noqa: E402
from agent.tracing import Tracer  # noqa: E402

EXPECT = {"coherent": "coherence_elevee", "incoherent": "coherence_faible", "generic": "indeterminee"}


async def main_async(a):
    cfg = load_cfg()
    tracer = Tracer(ROOT / "eval" / "trace.jsonl")
    rows = [r for r in csv.DictReader(open(ROOT / "data" / "image_pairs.csv", encoding="utf-8", newline=""))
            if r.get("split", "").strip() == "test"]
    if not rows:
        sys.exit("No split=test pair in data/image_pairs.csv (see docs/IMAGE_DATASET.md). No evaluation done.")
    llm = make_llm(cfg, tracer) if a.mode != "deterministic" else None
    res, fails = [], []
    async with Session(cfg, tracer) as tb:
        for r in rows:
            out = await analyze_article(tb, llm, cfg, tracer, article_id=r["article_id"], image_override=r["image_path"], mode=a.mode)
            got = out.get("coherence", {}).get("statut", "erreur")
            res.append((r["expected_match"], got))
            if got != EXPECT.get(r["expected_match"]):
                fails.append({"pair_id": r["pair_id"], "expected": r["expected_match"], "got": got,
                              "similarity": out.get("coherence", {}).get("similarite_clip"), "explication": out.get("coherence", {}).get("explication"),
                              "error": out.get("error")})
    tp = sum(1 for e, g in res if e == "incoherent" and g == "coherence_faible")
    fp = sum(1 for e, g in res if e != "incoherent" and g == "coherence_faible")
    fn = sum(1 for e, g in res if e == "incoherent" and g != "coherence_faible")
    conf = {}
    for e, g in res:
        conf.setdefault(e, {}).setdefault(g, 0); conf[e][g] += 1
    summary = {"n_pairs": len(res), "mode": a.mode, "alert_precision": round(tp / (tp + fp), 4) if tp + fp else None,
               "alert_recall": round(tp / (tp + fn), 4) if tp + fn else None, "confusion": conf, "failure_examples": fails,
               "note": "Thresholds provisional unless coherence.yaml says provisional: false."}
    (ROOT / "eval" / "results" / "coherence_test.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "failure_examples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="deterministic", choices=["deterministic", "multi", "single"])
    asyncio.run(main_async(ap.parse_args()))
