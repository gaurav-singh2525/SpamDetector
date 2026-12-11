"""Download Enron-Spam, load into DuckDB, clean, dedupe, and split by time."""
import json
import os
import urllib.request
import zipfile

import duckdb

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
ZIP_PATH = os.path.join(DATA_DIR, "enron_spam_data.zip")
CSV_PATH = os.path.join(DATA_DIR, "enron_spam_data.csv")
TRAIN_PATH = os.path.join(DATA_DIR, "train.parquet")
TEST_PATH = os.path.join(DATA_DIR, "test.parquet")
STATS_PATH = os.path.join(DATA_DIR, "data_stats.json")
URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"
TRAIN_FRACTION = 0.8


def download():
    """Fetch the zip once and extract enron_spam_data.csv into data/."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(CSV_PATH):
        return
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extract("enron_spam_data.csv", DATA_DIR)


def build(con):
    """Load, clean and dedupe with DuckDB SQL. Returns row counts."""
    con.execute(
        "CREATE OR REPLACE TABLE raw AS SELECT * FROM read_csv(?, header=true, all_varchar=true)",
        [CSV_PATH],
    )
    # Join subject + message, lowercase, collapse whitespace (normalized text).
    # TRY_CAST turns unparseable dates into NULL so they can be dropped.
    con.execute(r"""
        CREATE OR REPLACE TABLE clean AS
        SELECT trim(regexp_replace(lower(coalesce(Subject, '') || ' ' || coalesce(Message, '')),
                                   '\s+', ' ', 'g')) AS text,
               CASE WHEN "Spam/Ham" = 'spam' THEN 1 ELSE 0 END AS label,
               TRY_CAST(Date AS DATE) AS date
        FROM raw
    """)
    con.execute("DELETE FROM clean WHERE text = '' OR date IS NULL")
    # Exact-duplicate removal on normalized text; keep the earliest copy.
    con.execute("""
        CREATE OR REPLACE TABLE dedup AS
        SELECT * FROM clean
        QUALIFY row_number() OVER (PARTITION BY text ORDER BY date, label) = 1
    """)
    count = lambda t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
    return count("raw"), count("clean"), count("dedup")


def split(con):
    """Per class: oldest 80% by date -> train, newest 20% -> test. No shuffling.

    A single global date cut does not work here: all ham ends in 2002-03 while
    most spam is from 2004-2005, so the newest 20% would be 100% spam.
    """
    con.execute(f"""
        CREATE OR REPLACE TABLE ordered AS
        SELECT *, row_number() OVER (PARTITION BY label ORDER BY date, text) AS rn,
               floor(count(*) OVER (PARTITION BY label) * {TRAIN_FRACTION}) AS cut
        FROM dedup
    """)
    for path, cond in [(TRAIN_PATH, "rn <= cut"), (TEST_PATH, "rn > cut")]:
        con.execute(f"COPY (SELECT text, label, date FROM ordered WHERE {cond} "
                    f"ORDER BY date, text) TO '{path}' (FORMAT parquet)")
    ranges = {}
    for name, path in [("train", TRAIN_PATH), ("test", TEST_PATH)]:
        ranges[name] = {"rows": 0}
        for label, cls in [(0, "ham"), (1, "spam")]:
            rows, lo, hi = con.execute(
                "SELECT count(*), min(date), max(date) FROM read_parquet(?) WHERE label = ?",
                [path, label]).fetchone()
            ranges[name].update({cls: rows, f"{cls}_dates": f"{lo} .. {hi}"})
            ranges[name]["rows"] += rows
    return ranges


def main():
    download()
    con = duckdb.connect()
    n_raw, n_before, n_after = build(con)
    removed = n_before - n_after
    print(f"Raw rows: {n_raw}; dropped empty/bad-date rows: {n_raw - n_before}")
    print(f"Duplicates removed: {removed} of {n_before} ({100 * removed / n_before:.2f}%)")
    ranges = split(con)
    for name, r in ranges.items():
        print(f"{name}: {r['rows']} rows | ham {r['ham']} ({r['ham_dates']}) | "
              f"spam {r['spam']} ({r['spam_dates']})")
    stats = {"rows_raw": n_raw, "rows_before_dedupe": n_before, "rows_after_dedupe": n_after,
             "duplicates_removed": removed, "duplicates_removed_pct": round(100 * removed / n_before, 2),
             "split": ranges}
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
