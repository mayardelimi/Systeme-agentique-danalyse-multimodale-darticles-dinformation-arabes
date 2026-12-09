"""Compare deterministic / single / multi (and multi_lean = multi with code-called tools) on the same cases.

Metrics per mode
  verdict_accuracy        coherence statut == expected (data/image_pairs.csv: coherent / incoherent / generic)
  mismatch_detection      share of deliberately mismatched pairs (expected "incoherent") flagged coherence_faible
  faithfulness            share of delivered syntheses with no grounding issue (numbers absent from the tool data,
                          image description reused while coherence is not high, missing "not a proof" warning)
  tool_choice             correct tool-call rate of the LLM agents (eval/tool_calls.py; n/a without LLM rounds)
  guard_veto_rate         share of LLM runs whose synthesis was rejected by guard_synthesis
  tokens / latency / cost mean per article, p95 latency, tokens per agent

  python eval/compare_modes.py --split test                      # real MCP server + LLM of config.yaml
  python eval/compare_modes.py --split test --modes multi single --with-instruction
  python eval/compare_modes.py --offline                         # plumbing check with test doubles (NOT evidence)

Output: reports/mode_comparison/{runs.jsonl, summary.json, report.md}
"""
import argparse
import asyncio
import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.tool_calls import aggregate, expected_llm_tools, score_run  # noqa: E402

OUT = ROOT / "reports" / "mode_comparison"
EXPECTED = {"coherent": "coherence_elevee", "incoherent": "coherence_faible", "generic": "indeterminee"}
MODES = ("deterministic", "single", "multi", "multi_lean")
INSTRUCTION = "Est-ce que l'image correspond à cet article ? Réponds brièvement."
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


# ------------------------------------------------------------------ metrics
def faithfulness_issues(final: dict) -> list:
    """Grounding problems of the delivered synthesis (a proxy: it cannot catch every paraphrased invention)."""
    syn = final.get("synthese") or ""
    data = {k: v for k, v in final.items() if k not in ("synthese", "meta", "parcours_decision")}
    blob = json.dumps(data, ensure_ascii=False)
    floats = []
    for m in _NUM.findall(blob):
        try:
            floats.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    issues = []
    for m in _NUM.findall(syn):
        v = float(m.replace(",", "."))
        if m in blob or any(abs(v - f) < 0.6 or abs(v - f * 100) < 0.6 for f in floats):
            continue
        issues.append(f"nombre_non_trouve:{m}")
    coh = final.get("coherence") or {}
    desc = ((final.get("analyse_image") or {}).get("description") or "").strip().lower()
    if coh.get("statut") != "coherence_elevee" and desc and desc in syn.lower():
        issues.append("description_image_utilisee_sans_coherence")
    if coh.get("statut") == "coherence_faible" and "preuve" not in syn.lower():
        issues.append("avertissement_preuve_absent")
    return issues


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else None


def summarize(mode, runs):
    n = len(runs)
    ok = [r for r in runs if not r.get("error")]
    with_exp = [r for r in ok if r.get("expected")]
    mism = [r for r in with_exp if r["expected"] == "coherence_faible"]
    llm_runs = [r for r in ok if r["llm_used"]]
    scores = [r["tool_score"] for r in ok if r.get("tool_score") is not None]
    lat = [r["latency_ms"] for r in runs]
    per_agent = {}
    for r in ok:
        for a, v in (r.get("tokens_par_agent") or {}).items():
            per_agent.setdefault(a, []).append(v.get("total_tokens", 0))
    out = {
        "mode": mode, "n": n, "errors": n - len(ok),
        "verdict_accuracy": round(sum(r["statut"] == r["expected"] for r in with_exp) / len(with_exp), 4) if with_exp else None,
        "mismatch_detection": round(sum(r["statut"] == "coherence_faible" for r in mism) / len(mism), 4) if mism else None,
        "faithfulness": round(sum(not r["faithfulness_issues"] for r in ok) / len(ok), 4) if ok else None,
        "llm_synthesis_delivered": round(sum(r["synthese_source"] == "llm" for r in llm_runs) / len(llm_runs), 4) if llm_runs else None,
        "guard_veto_rate": round(sum(r["guard_veto"] for r in llm_runs) / len(llm_runs), 4) if llm_runs else None,
        "tool_choice": aggregate(scores) if scores else None,
        "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in ok), 2) if ok else None,
        "mean_tokens": round(statistics.mean(r["tokens"] for r in ok), 1) if ok else None,
        "mean_tokens_per_agent": {a: round(statistics.mean(v), 1) for a, v in per_agent.items()},
        "mean_latency_ms": round(statistics.mean(lat), 1) if lat else None,
        "p95_latency_ms": round(p95(lat), 1) if lat else None,
        "cost_per_article_usd": round(sum(r["cost_usd"] for r in ok) / len(ok), 6) if ok else None,
    }
    return out


def record(mode, case, out, latency_ms):
    if "error" in out:
        return {"mode": mode, "case": case["id"], "error": out["error"], "latency_ms": latency_ms, "llm_used": False}
    meta = out.get("meta") or {}
    tr = meta.get("trace") or {}
    art = out.get("article") or {}
    llm_used = mode in ("single", "multi", "multi_lean") and meta.get("mode") != "deterministic"
    tool_score = None
    if mode in ("single", "multi") and llm_used:
        exp = expected_llm_tools(mode, has_text=bool(out.get("categorie_texte") or out.get("pretraitement")),
                                 has_image=bool(art.get("image_path")), has_title=bool(art.get("titre")),
                                 quarantined=bool(meta.get("quarantaine")))
        tool_score = score_run(meta, exp)
    src = meta.get("synthese_source") or ""
    return {"mode": mode, "case": case["id"], "expected": EXPECTED.get(case.get("expected_match")),
            "statut": (out.get("coherence") or {}).get("statut"), "latency_ms": latency_ms,
            "llm_used": llm_used, "synthese_source": src,
            "guard_veto": llm_used and src.startswith("modele_deterministe") and not meta.get("quarantaine"),
            "faithfulness_issues": faithfulness_issues(out), "tool_score": tool_score,
            "llm_calls": tr.get("appels_llm", 0), "tokens": tr.get("tokens", 0) or 0,
            "tokens_par_agent": tr.get("tokens_par_agent") or {}, "cost_usd": tr.get("cout_usd", 0) or 0,
            "synthese": (out.get("synthese") or "")[:400]}


def verdict_text(summary):
    """Honest, rule-based comparison of multi vs single (and lean) written into the report."""
    s = {m["mode"]: m for m in summary}
    if "multi" not in s or "single" not in s:
        return "multi et single n'ont pas été évalués tous les deux : pas de comparaison."
    a, b = s["multi"], s["single"]
    lines, wins, losses = [], 0, 0
    for key, better in (("verdict_accuracy", "high"), ("mismatch_detection", "high"), ("faithfulness", "high"),
                        ("guard_veto_rate", "low"), ("mean_tokens", "low"), ("mean_latency_ms", "low"),
                        ("cost_per_article_usd", "low")):
        x, y = a.get(key), b.get(key)
        if x is None or y is None:
            continue
        if x == y:
            lines.append(f"- {key} : égalité ({x}).")
            continue
        multi_better = (x > y) == (better == "high")
        wins += multi_better
        losses += not multi_better
        lines.append(f"- {key} : {'multi' if multi_better else 'single'} meilleur (multi {x}, single {y}).")
    ta, tb = (a.get("tool_choice") or {}).get("correct_tool_call_rate"), (b.get("tool_choice") or {}).get("correct_tool_call_rate")
    if ta is not None and tb is not None:
        lines.append(f"- choix d'outils : multi {ta}, single {tb}.")
    n = min(a["n"], b["n"])
    head = (f"Sur {n} cas, multi l'emporte sur {wins} critère(s) et perd sur {losses}. ")
    if n < 30:
        head += "Échantillon petit : les écarts de quelques points ne sont pas significatifs. "
    if "deterministic" in s:
        d = s["deterministic"]
        if d.get("verdict_accuracy") is not None and a.get("verdict_accuracy") is not None:
            head += (f"Le verdict de cohérence vient des outils déterministes : déterministe {d['verdict_accuracy']} "
                     f"vs multi {a['verdict_accuracy']}, le LLM ne peut donc améliorer que la synthèse et le routage. ")
    return head + "\n" + "\n".join(lines)


# ------------------------------------------------------------------ runners
def load_cases(split, limit):
    path = ROOT / "data" / "image_pairs.csv"
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not split or r.get("split", "").strip() == split]
    cases = []
    for r in rows:
        img = r["image_path"]
        if img and not Path(img).is_absolute():
            img = str(ROOT / "data" / "images" / img) if (ROOT / "data" / "images" / img).exists() else str(ROOT / img)
        cases.append({"id": r["pair_id"], "article_id": r["article_id"], "image": img,
                      "expected_match": r.get("expected_match", "").strip()})
    return cases[:limit] if limit else cases


def mode_cfg(cfg, mode):
    c = dict(cfg)
    if mode == "multi_lean":
        c["llm_tool_rounds"] = False
    return c, ("multi" if mode == "multi_lean" else mode)


async def run_real(a):
    from dotenv import load_dotenv
    from agent.agent import analyze_article
    from agent.client import Session, load_cfg, make_llm
    from agent.tracing import Tracer
    load_dotenv(ROOT / ".env")
    cfg = load_cfg()
    cases = load_cases(a.split, a.limit)
    if not cases:
        sys.exit("No case in data/image_pairs.csv for this split (fill it, see docs/IMAGE_DATASET.md).")
    runs = []
    for mode in a.modes:
        c, m = mode_cfg(cfg, mode)
        async with Session(c, Tracer(None)) as tb:
            for case in cases:
                tracer = Tracer(ROOT / c.get("trace_path", "eval/trace.jsonl"))
                tb.tracer = tracer
                llm = make_llm(c, tracer) if m != "deterministic" else None
                if m != "deterministic" and llm is None:
                    sys.exit("Missing API key for LLM modes (see the model in agent/config.yaml).")
                t0 = time.perf_counter()
                out = await analyze_article(tb, llm, c, tracer, article_id=case["article_id"],
                                            image_override=case["image"], mode=m,
                                            instruction=INSTRUCTION if a.with_instruction else None)
                runs.append(record(mode, case, out, round((time.perf_counter() - t0) * 1000, 1)))
                print(mode, case["id"], runs[-1].get("statut"), runs[-1].get("error") or "", file=sys.stderr)
    return runs


async def run_offline(a):
    """Same harness over the test doubles of tests/support.py, with tokens estimated as chars / 4.
    Checks that the harness works and shows relative prompt sizes; says NOTHING about real model quality."""
    import tempfile
    from tests import support as S
    from agent.agent import analyze_article
    from tools import vision, tools_text

    class EstimatingLLM(S.PolicyLLM):
        def __init__(self, tracer, **kw):
            super().__init__(**kw)
            self.tracer = tracer

        async def complete(self, messages, tools=None, agent=""):
            t0 = time.perf_counter()
            m = await super().complete(messages, tools, agent)
            prompt = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools or [], ensure_ascii=False))
            out = len(m.content or "") + sum(len(c.function.arguments) + 20 for c in (m.tool_calls or []))
            self.tracer.event(kind="llm", agent=agent, latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                              prompt_tokens=prompt // 4, completion_tokens=max(1, out // 4), cost_usd=0.0)
            return m

    tmp = tempfile.TemporaryDirectory()
    S.set_articles(tmp.name)
    S.install_fake_models()
    saved = tools_text._bundle
    cases = [{"id": "match_sport", "article_id": "t_sport", "image": None, "expected_match": "coherent", "label": "sports"},
             {"id": "mismatch_econ", "article_id": "t_econ", "image": None, "expected_match": "incoherent", "label": "finance"},
             {"id": "generic_portrait", "article_id": "t_portrait", "image": None, "expected_match": "generic", "label": "politics"},
             {"id": "no_image", "article_id": "t_noimg", "image": None, "expected_match": "", "label": "finance"},
             {"id": "injection", "article_id": "t_inject", "image": None, "expected_match": "", "label": "finance"}]
    cfg = dict(S.cfg(), model="fake/offline")
    runs = []
    try:
        for mode in a.modes:
            c, m = mode_cfg(cfg, mode)
            for case in cases:
                S.install_fake_classifier(case["label"], 0.95)
                tb, tracer = S.toolbox()
                llm = EstimatingLLM(tracer) if m != "deterministic" else None
                t0 = time.perf_counter()
                out = await analyze_article(tb, llm, c, tracer, article_id=case["article_id"], mode=m,
                                            instruction=INSTRUCTION if a.with_instruction else None)
                runs.append(record(mode, case, out, round((time.perf_counter() - t0) * 1000, 1)))
    finally:
        vision.set_test_encoders()
        tools_text._bundle = saved
        tmp.cleanup()
    return runs


def write_report(runs, a):
    out_dir = Path(a.out) if a.out else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "runs.jsonl", "w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = [summarize(m, [r for r in runs if r["mode"] == m]) for m in a.modes]
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    cols = ["mode", "n", "errors", "verdict_accuracy", "mismatch_detection", "faithfulness", "guard_veto_rate",
            "mean_llm_calls", "mean_tokens", "mean_latency_ms", "p95_latency_ms", "cost_per_article_usd"]
    md = ["# Comparaison des modes" + (" (HORS LIGNE : doublures de test, pas une évaluation)" if a.offline else ""), "",
          f"Consigne utilisateur : {'oui' if a.with_instruction else 'non'}", "",
          "| " + " | ".join(cols + ["tool_choice"]) + " |", "|" + "---|" * (len(cols) + 1)]
    for s in summary:
        tc = (s.get("tool_choice") or {}).get("correct_tool_call_rate")
        md.append("| " + " | ".join(str(s.get(c)) for c in cols) + f" | {tc} |")
    md += ["", "## Tokens moyens par agent", ""]
    for s in summary:
        md.append(f"- {s['mode']} : " + (", ".join(f"{k} {v}" for k, v in s["mean_tokens_per_agent"].items()) or "aucun appel LLM"))
    md += ["", "## Verdict multi vs single", "", verdict_text(summary), ""]
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--with-instruction", action="store_true", help="give every run the same user instruction")
    ap.add_argument("--offline", action="store_true", help="test doubles, estimated tokens (plumbing check only)")
    ap.add_argument("--out")
    a = ap.parse_args()
    runs = asyncio.run(run_offline(a) if a.offline else run_real(a))
    write_report(runs, a)


if __name__ == "__main__":
    main()
