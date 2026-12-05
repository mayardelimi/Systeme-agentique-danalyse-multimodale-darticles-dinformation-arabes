"""Macro-F1 of classify_text on the held-out test split of data/corpus.json (needs the trained model).
    python eval/eval_classification.py [--limit 1000]
Writes eval/results/classification.json (metrics + misclassified examples)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from tools import tools_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    raw = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
    arts = [x for x in (raw["articles"] if isinstance(raw, dict) else raw) if x.get("split") == "test"]
    arts = arts[: a.limit] if a.limit else arts
    y, p, low, fails = [], [], 0, []
    for x in arts:
        r = tools_text.classify(x["text_raw"])
        if "error" in r:
            fails.append({"id": x["id"], "error": r["error"]}); continue
        y.append(x["label"]); p.append(r["category"]); low += r["low_confidence"]
        if x["label"] != r["category"] and len(fails) < 25:
            fails.append({"id": x["id"], "gold": x["label"], "pred": r["category"], "confidence": r["confidence"]})
    labels = sorted(set(y))
    out = {"n": len(y), "n_errors_tool": sum(1 for f in fails if "error" in f), "macro_f1": round(f1_score(y, p, average="macro"), 4),
           "low_confidence_rate": round(low / max(len(y), 1), 4), "labels": labels,
           "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
           "report": classification_report(y, p, output_dict=True, zero_division=0), "failure_examples": fails}
    (ROOT / "eval" / "results").mkdir(exist_ok=True)
    (ROOT / "eval" / "results" / "classification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"n={out['n']}  macro-F1={out['macro_f1']}  low-confidence rate={out['low_confidence_rate']}")


if __name__ == "__main__":
    main()
