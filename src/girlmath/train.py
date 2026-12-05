"""Train and evaluate the girl math rule classifier.

Model: TF-IDF (word 1-2 grams) + one-vs-rest logistic regression, one
binary classifier per rule (a sentence can trigger several rules).

Evaluation:
  1. held-out 20% of the synthetic data
  2. data/handwritten_test.csv: sentences written by hand in a different
     style from the generator, to show how well it generalises
  3. the number extractor, checked against the warehouse's true values

Outputs: models/classifier.joblib, reports/metrics.json, web/data/model.json
Usage:   python -m girlmath.train
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from girlmath.extract import extract
from girlmath.rules import LABELS

TEXT_LABELS = [l for l in LABELS if l != "under_five"]  # under_five is numeric, handled by the extractor
TRAINING = Path("data/processed/training.csv")
HANDWRITTEN = Path("data/handwritten_test.csv")
DB = Path("data/girlmath.db")


def split_labels(s) -> list[str]:
    if not isinstance(s, str) or not s:
        return []
    return [l for l in s.split("|") if l in TEXT_LABELS]


def build() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000)),
        ("clf", OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000))),
    ])


def score(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    return {
        "micro_f1": round(f1_score(y_true, y_pred, average="micro", zero_division=0), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "exact_match": round(accuracy_score(y_true, y_pred), 4),
        "per_label": {lab: {"precision": round(p[i], 3), "recall": round(r[i], 3), "f1": round(f[i], 3),
                            "support": int(s[i])} for i, lab in enumerate(TEXT_LABELS)},
    }


def extractor_accuracy(n: int = 1500) -> dict:
    with sqlite3.connect(DB) as con:
        df = pd.read_sql(f"SELECT * FROM purchases ORDER BY purchase_id LIMIT {n}", con)
    hits = {k: 0 for k in ["price", "original_price", "refund", "split", "uses"]}
    for r in df.itertuples():
        e = extract(r.text)
        hits["price"] += e["price"] is not None and abs(e["price"] - r.price) < 0.01
        hits["original_price"] += abs(e["original_price"] - r.original_price) <= 1.0
        hits["refund"] += abs(e["refund"] - r.refund) < 0.01
        hits["split"] += e["split"] == r.split
        hits["uses"] += e["uses"] == r.uses
    return {k: round(v / len(df), 4) for k, v in hits.items()} | {"rows_checked": len(df)}


def export_for_browser(model: Pipeline, path: Path) -> None:
    """Write everything the browser needs to run the model without Python."""
    tfidf: TfidfVectorizer = model.named_steps["tfidf"]
    clf: OneVsRestClassifier = model.named_steps["clf"]
    vocab = {t: int(i) for t, i in tfidf.vocabulary_.items()}
    payload = {
        "labels": TEXT_LABELS,
        "ngram_range": list(tfidf.ngram_range),
        "vocab": vocab,
        "idf": [round(float(x), 4) for x in tfidf.idf_],
        "coef": [[round(float(x), 4) for x in est.coef_[0]] for est in clf.estimators_],
        "intercept": [round(float(est.intercept_[0]), 4) for est in clf.estimators_],
        "threshold": 0.5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(TRAINING, keep_default_na=False)
    mlb = MultiLabelBinarizer(classes=TEXT_LABELS)
    y = mlb.fit_transform(df["labels"].map(split_labels))
    X_train, X_test, y_train, y_test = train_test_split(df["text"], y, test_size=0.2, random_state=7)

    model = build().fit(X_train, y_train)
    synthetic = score(y_test, model.predict(X_test))

    hw = pd.read_csv(HANDWRITTEN, keep_default_na=False)
    y_hw = mlb.transform(hw["labels"].map(split_labels))
    hw_pred = model.predict(hw["text"])
    handwritten = score(y_hw, hw_pred)
    misses = [{"text": t, "expected": [l for l, v in zip(TEXT_LABELS, yt) if v],
               "predicted": [l for l, v in zip(TEXT_LABELS, yp) if v]}
              for t, yt, yp in zip(hw["text"], y_hw, hw_pred) if not np.array_equal(yt, yp)]

    # final model on all synthetic data
    final = build().fit(df["text"], y)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(final, "models/classifier.joblib")
    export_for_browser(final, Path("web/data/model.json"))

    metrics = {
        "train_rows": len(X_train), "test_rows": len(X_test), "handwritten_rows": len(hw),
        "synthetic_test": synthetic, "handwritten_test": handwritten,
        "handwritten_misses": misses, "extractor_accuracy": extractor_accuracy(),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    Path("web/data/metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ["train_rows", "test_rows", "extractor_accuracy"]}, indent=1))
    for name in ["synthetic_test", "handwritten_test"]:
        m = metrics[name]
        print(name, {k: m[k] for k in ["micro_f1", "macro_f1", "exact_match"]})
    print(f"{len(misses)} handwritten sentences not fully right")


if __name__ == "__main__":
    main()
