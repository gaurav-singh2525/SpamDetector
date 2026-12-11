"""List the test emails where Linear SVM and DistilBERT disagree.

Input: test_predictions.csv written by experiments/distilbert_kaggle.ipynb, plus the
local data/test.parquet from data.py. Both models' decisions use their thresholds tuned
on validation. Usage:

    python experiments/disagreements.py [path/to/test_predictions.csv]

Prints a summary and writes disagreements.csv next to the input file.
"""
import hashlib
import os
import sys

import duckdb
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PREDICTIONS = os.path.join(ROOT, "experiments", "output", "test_predictions.csv")
SHOW_PER_GROUP = 5


def load_aligned(path):
    """Join predictions to the test emails by row id, refusing if they are not the same emails."""
    preds = pd.read_csv(path)
    test = duckdb.execute("SELECT text, label, date FROM read_parquet(?)",
                          [os.path.join(ROOT, "data", "test.parquet")]).df()
    if preds.row_id.max() >= len(test):
        sys.exit(f"{path} has row ids beyond data/test.parquet ({len(test)} rows)")
    rows = test.iloc[preds.row_id].reset_index(drop=True)
    sha1 = rows.text.map(lambda t: hashlib.sha1(t.encode()).hexdigest())
    if (sha1 != preds.text_sha1).any() or (rows.label.values != preds.label.values).any():
        sys.exit(f"{path} does not match data/test.parquet: regenerate data/ with data.py "
                 f"at the commit the notebook used")
    return pd.concat([preds, rows[["date", "text"]]], axis=1)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PREDICTIONS
    df = load_aligned(path)
    agree = df.svm_spam == df.bert_spam
    dis = df[~agree].copy()
    # With two labels, when the models disagree exactly one of them is right.
    svm_right = dis.svm_spam == dis.label
    dis["correct_model"] = svm_right.map({True: "Linear SVM", False: "DistilBERT"})
    dis["wrong_model_error"] = dis.label.map({0: "false positive", 1: "false negative"})
    dis["label"] = dis.label.map({0: "ham", 1: "spam"})
    dis["date"] = dis.date.astype(str)
    dis["text"] = dis.text.str[:500]

    both_wrong = int((agree & (df.svm_spam != df.label)).sum())
    print(f"{len(df)} test emails | agree on {int(agree.sum())} ({agree.mean():.1%}) "
          f"| disagree on {len(dis)} | both wrong on {both_wrong}")
    groups = dis.groupby(["correct_model", "wrong_model_error"])
    print(groups.size().rename("emails").to_string(), "\n")
    for (right, error), g in groups:
        wrong = "DistilBERT" if right == "Linear SVM" else "Linear SVM"
        print(f"--- {right} right, {wrong} made a {error} ({len(g)}) ---")
        # Most confident mistakes first, by the wrong model's own score.
        score = "bert_prob" if wrong == "DistilBERT" else "svm_score"
        g = g.sort_values(score, ascending=(error == "false negative"))
        for r in g.head(SHOW_PER_GROUP).itertuples():
            print(f"[row {r.row_id}, {r.date}, {r.label}] svm={r.svm_score:+.3f} bert={r.bert_prob:.3f} "
                  f"| {r.text[:140]}")
        print()

    out = os.path.join(os.path.dirname(os.path.abspath(path)), "disagreements.csv")
    cols = ["row_id", "date", "label", "correct_model", "wrong_model_error",
            "svm_score", "svm_spam", "bert_prob", "bert_spam", "text"]
    dis[cols].sort_values(["correct_model", "wrong_model_error", "row_id"]).to_csv(out, index=False)
    print(f"wrote {len(dis)} rows to {out}")


if __name__ == "__main__":
    main()
