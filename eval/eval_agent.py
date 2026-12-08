"""Agent-level metrics: valid-JSON rate, correct tool-call rate, mean latency, tokens, failures.
    python eval/eval_agent.py --ids sanad_000006 sanad_000007 --modes multi single
    python eval/eval_agent.py --pairs-split test --modes multi single      # uses data/image_pairs.csv
Needs mcp + GEMINI_API_KEY (LLM modes). Each article costs ~4 LLM calls in multi mode and ~2-6 in single mode."""
import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from agent.agent import analyze_article  # noqa: E402
from agent.client import Session, load_cfg, make_llm  # noqa: E402
from agent.tracing import Tracer  # noqa: E402
from eval.tool_calls import aggregate, expected_llm_tools, score_run  # noqa: E402



def _image_readable(path):
    """False when an image path is given but no file exists there (calculate_similarity not expected)."""
    return not path or Path(path).exists() or (ROOT / path).exists()

async def main_async(a):
    cfg = load_cfg()
    items = [(i, None) for i in a.ids]
    if a.pairs_split:
        with open(ROOT / "data" / "image_pairs.csv", encoding="utf-8", newline="") as f:
            items += [(r["article_id"], r["image_path"]) for r in csv.DictReader(f) if r.get("split", "").strip() == a.pairs_split]
    if not items:
        sys.exit("Nothing to evaluate (give --ids or --pairs-split).")
    report = {}
    for mode in a.modes:
        tracer = Tracer(ROOT / "eval" / "trace.jsonl")
        llm = make_llm(cfg, tracer)
        if mode != "deterministic" and llm is None:
            sys.exit("Missing API key for LLM modes (see the model in agent/config.yaml).")
        valid = 0; lat, tok, cost, fails, scores = [], 0, 0.0, [], []
        async with Session(cfg, tracer) as tb:
            for aid, img in items:
                t0 = time.perf_counter()
                out = await analyze_article(tb, llm, cfg, tracer, article_id=aid, image_override=img, mode=mode)
                lat.append((time.perf_counter() - t0) * 1000)
                meta = out.get("meta", {})
                ok = "error" not in out and meta.get("schema_valide") is True
                valid += ok
                art = out.get("article") or {}
                exp = expected_llm_tools(mode, has_text=bool(out.get("pretraitement") or out.get("categorie_texte")),
                                         has_image=bool(img or art.get("image_path")), has_title=bool(art.get("titre")),
                                         quarantined=bool(meta.get("quarantaine")),
                                         image_ok=_image_readable(img or art.get("image_path")))
                sc = score_run(meta, exp)
                scores.append(sc)
                tok += meta.get("trace", {}).get("tokens", 0) or 0
                cost += meta.get("trace", {}).get("cout_usd", 0) or 0
                if not ok or not sc["correct"]:
                    fails.append({"article": aid, "valid": ok, "tools_ok": sc["correct"], "missing": sc["missing"],
                                  "unexpected": sc["unexpected"], "completed_by_orchestrator": sc["completed_by_orchestrator"],
                                  "error": out.get("error")})
        n = len(items)
        report[mode] = {"n": n, "json_valid_rate": round(valid / n, 4), **aggregate(scores),
                        "mean_latency_ms": round(sum(lat) / n, 1), "tokens_total": tok,
                        "cost_total_usd": round(cost, 6), "failure_examples": fails[:10]}
    (ROOT / "eval" / "results" / "agent_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=[]); ap.add_argument("--pairs-split", choices=["dev", "test"])
    ap.add_argument("--modes", nargs="+", default=["multi", "single"], choices=["multi", "single", "deterministic"])
    asyncio.run(main_async(ap.parse_args()))
