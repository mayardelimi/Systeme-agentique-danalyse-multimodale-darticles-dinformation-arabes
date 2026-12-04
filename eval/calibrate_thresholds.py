"""Calibrate the CLIP thresholds (coherence.yaml: thresholds.low / thresholds.high) on the DEV pairs.

  python eval/calibrate_thresholds.py                 # computes real CLIP scores for split=dev pairs
  python eval/calibrate_thresholds.py --scores-csv s.csv   # columns: pair_id,similarity,expected_match
  python eval/calibrate_thresholds.py --apply         # also writes the thresholds in coherence.yaml

low  : alert threshold. Positive class = incoherent pair, predicted when similarity < low.
       Chosen as the threshold with the best precision among those reaching target recall.
high : coherence threshold. Positive class = coherent pair, predicted when similarity >= high.
       Chosen as the threshold with the best recall among those reaching target precision.
Only split=dev pairs are used. split=test pairs are reserved for eval/eval_coherence.py.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

MIN_PER_CLASS = 30


def _pr(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return round(p, 4), round(r, 4), round(2 * p * r / (p + r), 4) if p + r else 0.0


def calibrate(scores, labels, target_recall=0.90, target_precision=0.95):
    if len(scores) != len(labels):
        raise ValueError("scores and labels differ in length")
    n_inc, n_coh = labels.count("incoherent"), labels.count("coherent")
    if not n_inc or not n_coh:
        raise ValueError("need at least one 'coherent' and one 'incoherent' pair")
    pts = sorted(set(scores))
    cands = [pts[0] - 1e-6] + [(a + b) / 2 for a, b in zip(pts, pts[1:])] + [pts[-1] + 1e-6]
    low_curve, high_curve = [], []
    for t in cands:
        tp = sum(1 for s, y in zip(scores, labels) if s < t and y == "incoherent")
        fp = sum(1 for s, y in zip(scores, labels) if s < t and y == "coherent")
        p, r, f = _pr(tp, fp, n_inc - tp)
        low_curve.append({"t": round(t, 4), "precision": p, "recall": r, "f1": f})
        tp = sum(1 for s, y in zip(scores, labels) if s >= t and y == "coherent")
        fp = sum(1 for s, y in zip(scores, labels) if s >= t and y == "incoherent")
        p, r, f = _pr(tp, fp, n_coh - tp)
        high_curve.append({"t": round(t, 4), "precision": p, "recall": r, "f1": f})
    ok = [c for c in low_curve if c["recall"] >= target_recall]
    low = max(ok, key=lambda c: (c["precision"], -c["t"])) if ok else max(low_curve, key=lambda c: c["f1"])
    ok = [c for c in high_curve if c["precision"] >= target_precision]
    high = max(ok, key=lambda c: (c["recall"], -c["t"])) if ok else max(high_curve, key=lambda c: c["f1"])
    warnings = []
    if min(n_inc, n_coh) < MIN_PER_CLASS:
        warnings.append(f"only {n_coh} coherent / {n_inc} incoherent pairs: fewer than {MIN_PER_CLASS} per class, "
                        "thresholds are unreliable (keep them marked provisional).")
    if high["t"] < low["t"]:
        high = dict(high, t=low["t"])
        warnings.append("high < low after selection; high was raised to low (no indeterminate band).")
    return {"low": low["t"], "high": high["t"], "low_metrics": low, "high_metrics": high,
            "n_coherent": n_coh, "n_incoherent": n_inc, "target_recall": target_recall,
            "target_precision": target_precision, "warnings": warnings,
            "curve_low": low_curve, "curve_high": high_curve}


def _load_pairs(split):
    path = ROOT / "data" / "image_pairs.csv"
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("split", "").strip() == split]


def compute_scores(rows):
    """Real CLIP scores, same text recipe as the agent: title + summary (config similarity_text_max_chars)."""
    import yaml
    from tools import tools_analysis, tools_similarity
    cfg = yaml.safe_load((ROOT / "agent" / "config.yaml").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
    idx = {str(a["id"]): a for a in (raw["articles"] if isinstance(raw, dict) else raw)}
    out, skipped = [], []
    reg = {}
    class _M:
        def tool(self):
            return lambda fn: reg.setdefault(fn.__name__, fn)
    tools_analysis.register(_M())
    for r in rows:
        a = idx.get(r["article_id"])
        if not a:
            skipped.append((r["pair_id"], "article not in corpus")); continue
        ana = reg["analyze_text"](text=a.get("text_raw") or a.get("text"))
        summ = ana.get("summary") if "error" not in ana else None
        txt = ". ".join(p for p in (a.get("title"), summ) if p)[: int(cfg.get("similarity_text_max_chars", 300))]
        try:
            res = tools_similarity.calculate_similarity_impl(txt, r["image_path"])
        except Exception as e:
            skipped.append((r["pair_id"], getattr(e, "message", str(e)))); continue
        out.append((r["pair_id"], res["similarite"], r["expected_match"].strip()))
    return out, skipped


def _plot(res, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, key, title in ((ax[0], "curve_low", "Incoherence alert (positive = incoherent)"),
                          (ax[1], "curve_high", "High coherence (positive = coherent)")):
        a.plot([c["recall"] for c in res[key]], [c["precision"] for c in res[key]], marker=".")
        a.set_xlabel("recall"); a.set_ylabel("precision"); a.set_title(title, fontsize=9); a.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores-csv"); ap.add_argument("--target-recall", type=float, default=0.90)
    ap.add_argument("--target-precision", type=float, default=0.95); ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if a.scores_csv:
        with open(a.scores_csv, encoding="utf-8", newline="") as f:
            rows = [(r["pair_id"], float(r["similarity"]), r["expected_match"]) for r in csv.DictReader(f)]
        skipped = []
    else:
        pairs = _load_pairs("dev")
        if not pairs:
            sys.exit("No split=dev pair in data/image_pairs.csv: see docs/IMAGE_DATASET.md. Nothing to calibrate.")
        rows, skipped = compute_scores(pairs)
    usable = [r for r in rows if r[2] in ("coherent", "incoherent")]
    generic = [r for r in rows if r[2] == "generic"]
    res = calibrate([r[1] for r in usable], [r[2] for r in usable], a.target_recall, a.target_precision)
    res.update({"n_generic_excluded": len(generic), "skipped": skipped})
    out = ROOT / "eval" / "results"; out.mkdir(parents=True, exist_ok=True)
    (out / "thresholds_dev.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot(res, out / "pr_curves_dev.png")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("curve")}, ensure_ascii=False, indent=2))
    if a.apply:
        p = ROOT / "server" / "config" / "coherence.yaml"
        s = p.read_text(encoding="utf-8")
        s = re.sub(r"(\n  high:\s*)[0-9.]+", rf"\g<1>{res['high']}", s)
        s = re.sub(r"(\n  low:\s*)[0-9.]+", rf"\g<1>{res['low']}", s)
        if not res["warnings"]:
            s = s.replace("provisional: true", "provisional: false")
        p.write_text(s, encoding="utf-8")
        print("coherence.yaml updated" + (" (still PROVISIONAL: see warnings)" if res["warnings"] else ""))


if __name__ == "__main__":
    main()
