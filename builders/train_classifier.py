"""Train the Arabic text classifier (TF-IDF + Calibrated LinearSVC) on SANAD train split.

Preserves the train/val/test split in data/corpus.json (no data leakage: test split is never touched).
Matches the pipeline in notebooks/train_tfidf_svc.ipynb.

Usage:
    python builders/train_classifier.py
    python builders/train_classifier.py --corpus data/corpus.json --out server/models/tfidf_svc.joblib
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from tools.tools_text import normalize_arabic  # noqa: E402


def build_model(c_svc: float = 0.5) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.8,
                                 sublinear_tf=True, max_features=300_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 sublinear_tf=True, max_features=400_000)),
    ])
    clf = CalibratedClassifierCV(LinearSVC(C=c_svc), method="sigmoid", cv=5)
    return Pipeline([("tfidf", feats), ("clf", clf)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=os.environ.get("CORPUS_PATH", str(ROOT / "data" / "corpus.json")))
    ap.add_argument("--out", default=os.environ.get("CLASSIFIER_PATH", str(ROOT / "server" / "models" / "tfidf_svc.joblib")))
    ap.add_argument("--c-svc", type=float, default=0.5)
    args = ap.parse_args()

    d = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    articles = d["articles"] if isinstance(d, dict) else d
    labels = sorted(d["meta"]["labels"]) if isinstance(d, dict) and "meta" in d else sorted({r["label"] for r in articles})

    split = defaultdict(lambda: {"X": [], "y": []})
    for r in articles:
        s = r.get("split", "train")
        text_norm = r.get("text_norm") or normalize_arabic(r["text_raw"])
        split[s]["X"].append(text_norm)
        split[s]["y"].append(r["label"])

    x_tr, y_tr = split["train"]["X"], split["train"]["y"]
    x_va, y_va = split["val"]["X"], split["val"]["y"]
    if not x_tr:
        raise SystemExit("No training articles found in corpus.")

    print(f"Training TF-IDF + Calibrated LinearSVC on {len(x_tr)} train articles (val={len(x_va)}, test untouched)...")
    t0 = time.time()
    model = build_model(c_svc=args.c_svc)
    model.fit(x_tr, y_tr)
    print(f"Trained in {time.time() - t0:.1f}s")

    if x_va:
        proba_va = model.predict_proba(x_va)
        pred_va = np.array(list(model.classes_))[proba_va.argmax(1)]
        val_f1 = f1_score(y_va, pred_va, average="macro")
        print(f"VAL macro-F1: {val_f1:.4f}")
        print(classification_report(y_va, pred_va, labels=labels, digits=3, zero_division=0))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "labels": labels}, out_path)
    print(f"Saved classifier to {out_path}")


if __name__ == "__main__":
    main()
