"""Leakage checks. Run after `python data.py && python train.py`."""
import itertools
import os

import duckdb
import joblib
from sklearn.base import clone

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS = [os.path.join(ROOT, "data", f"{name}.parquet") for name in ("train", "val", "test")]
TRAIN = SPLITS[0]


def test_no_text_in_both_train_and_test():
    for a, b in itertools.combinations(SPLITS, 2):  # train/val, train/test, val/test
        overlap = duckdb.execute(
            "SELECT count(*) FROM (SELECT text FROM read_parquet(?) INTERSECT SELECT text FROM read_parquet(?))",
            [a, b],
        ).fetchone()[0]
        assert overlap == 0, (a, b)


def test_train_dates_not_after_test_dates():
    # Checked per class: the split is a per-class time split (see README).
    q = "SELECT {}(date) FROM read_parquet(?) WHERE label = ?"
    for label in (0, 1):
        for earlier, later in zip(SPLITS, SPLITS[1:]):  # train <= val <= test
            last = duckdb.execute(q.format("max"), [earlier, label]).fetchone()[0]
            first = duckdb.execute(q.format("min"), [later, label]).fetchone()[0]
            assert last <= first, (label, earlier, later)


def test_vectorizer_fit_on_train_only():
    saved = joblib.load(os.path.join(ROOT, "models", "vectorizer.joblib"))
    train_text = duckdb.execute("SELECT text FROM read_parquet(?)", [TRAIN]).df().text
    refit = clone(saved).fit(train_text)  # same params, train rows only
    assert refit.vocabulary_ == saved.vocabulary_
