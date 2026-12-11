"""Fit TF-IDF + models on train, evaluate on test, save artifacts to models/."""
import json
import os

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_curve)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
MAX_FPR = 0.01
KEYWORDS = ["free", "click here", "unsubscribe", "viagra", "cialis", "pills", "prescription",
            "guarantee", "winner", "cash", "credit", "loan", "mortgage", "cheap", "discount",
            "offer", "limited time", "act now", "money back", "$$$", "100%"]


def load(name):
    return duckdb.sql(f"SELECT text, label, date FROM read_parquet('{DATA_DIR}/{name}.parquet')").df()


def make_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2)


def keyword_scores(texts):
    """Baseline: number of spam keywords present in the email."""
    return np.array([sum(k in t for k in KEYWORDS) for t in texts], dtype=float)


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)  # LinearSVC has no probabilities


def metrics(y, pred, s):
    return {"precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "pr_auc": average_precision_score(y, s)}


def fpr_threshold(y_val, s_val, y_test, s_test):
    """Pick the lowest threshold with FPR under MAX_FPR on validation; apply it to test."""
    fpr, _, thr = roc_curve(y_val, s_val, drop_intermediate=False)
    i = np.where(fpr < MAX_FPR)[0][-1]
    pred = s_test >= thr[i]
    return {"threshold": float(thr[i]), "val_fpr": float(fpr[i]),
            "test_fpr": float(pred[y_test == 0].mean()),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred))}


def error_examples(test, s, threshold, n=10):
    df = test.assign(score=s, pred=(s >= threshold).astype(int))
    fp = df[(df.label == 0) & (df.pred == 1)].sort_values("score", ascending=False).head(n)
    fn = df[(df.label == 1) & (df.pred == 0)].sort_values("score").head(n)
    out = pd.concat([fp.assign(error="false positive"), fn.assign(error="false negative")])
    out["text"] = out.text.str[:500]
    out["date"] = out.date.astype(str)
    return out[["error", "label", "score", "date", "text"]]


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    train, val, test = load("train"), load("val"), load("test")
    y_train, y_val, y_test = train.label.values, val.label.values, test.label.values

    vec = make_vectorizer()
    X_train = vec.fit_transform(train.text)  # fit on train only
    X_val, X_test = vec.transform(val.text), vec.transform(test.text)
    print(f"Vocabulary size: {len(vec.vocabulary_)}")

    s = keyword_scores(test.text)
    rows = [{"model": "Keyword baseline", **metrics(y_test, s >= 1, s),
             "val_pr_auc": average_precision_score(y_val, keyword_scores(val.text))}]
    val_scores, test_scores, fitted = {}, {}, {}
    models = {"Multinomial NB": MultinomialNB(), "Logistic Regression": LogisticRegression(),
              "Linear SVM": LinearSVC(), "XGBoost": XGBClassifier()}
    for name, model in models.items():
        print(f"Training {name}")
        model.fit(X_train, y_train)
        val_scores[name], test_scores[name] = scores(model, X_val), scores(model, X_test)
        rows.append({"model": name, **metrics(y_test, model.predict(X_test), test_scores[name]),
                     "val_pr_auc": average_precision_score(y_val, val_scores[name])})
        fitted[name] = model
    results = pd.DataFrame(rows).round(4)

    # Model choice and thresholds use validation only; test is touched once, for reporting.
    best = results[results.model != "Keyword baseline"].sort_values("val_pr_auc").model.iloc[-1]
    thresholds = {name: fpr_threshold(y_val, val_scores[name], y_test, test_scores[name])
                  for name in dict.fromkeys([best, "Logistic Regression"])}
    errors = error_examples(test, test_scores[best], thresholds[best]["threshold"])

    with open(os.path.join(DATA_DIR, "data_stats.json")) as f:
        stats = json.load(f)
    stats.update({"vocabulary_size": len(vec.vocabulary_), "best_model": best,
                  "best_model_selection": "highest validation PR-AUC",
                  "max_fpr": MAX_FPR, "thresholds": thresholds})

    joblib.dump(vec, os.path.join(MODELS_DIR, "vectorizer.joblib"), compress=3)
    joblib.dump(fitted["Logistic Regression"], os.path.join(MODELS_DIR, "lr.joblib"), compress=3)
    results.to_csv(os.path.join(MODELS_DIR, "results.csv"), index=False)
    errors.to_csv(os.path.join(MODELS_DIR, "errors.csv"), index=False)
    with open(os.path.join(MODELS_DIR, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(results.to_string(index=False))
    print(f"Best model: {best}")
    for name, t in thresholds.items():
        print(f"{name} @ val FPR<{MAX_FPR:.0%}: threshold={t['threshold']:.4f} val_fpr={t['val_fpr']:.4f} "
              f"| test precision={t['precision']:.4f} recall={t['recall']:.4f} fpr={t['test_fpr']:.4f}")


if __name__ == "__main__":
    main()
