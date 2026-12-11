"""Leakage checks. Run after `python data.py && python train.py`."""
import os

import duckdb
import joblib
from sklearn.base import clone

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(ROOT, "data", "train.parquet")
TEST = os.path.join(ROOT, "data", "test.parquet")


def test_no_text_in_both_train_and_test():
    overlap = duckdb.execute(
        "SELECT count(*) FROM (SELECT text FROM read_parquet(?) INTERSECT SELECT text FROM read_parquet(?))",
        [TRAIN, TEST],
    ).fetchone()[0]
    assert overlap == 0


def test_train_dates_not_after_test_dates():
    # Checked per class: the split is a per-class time split (see README).
    for label in (0, 1):
        q = "SELECT {}(date) FROM read_parquet(?) WHERE label = ?"
        train_max = duckdb.execute(q.format("max"), [TRAIN, label]).fetchone()[0]
        test_min = duckdb.execute(q.format("min"), [TEST, label]).fetchone()[0]
        assert train_max <= test_min, f"label={label}"


def test_vectorizer_fit_on_train_only():
    saved = joblib.load(os.path.join(ROOT, "models", "vectorizer.joblib"))
    train_text = duckdb.execute("SELECT text FROM read_parquet(?)", [TRAIN]).df().text
    refit = clone(saved).fit(train_text)  # same params, train rows only
    assert refit.vocabulary_ == saved.vocabulary_
