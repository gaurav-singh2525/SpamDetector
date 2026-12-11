# Spam email classifier (Enron-Spam)

TF-IDF + classic models on the [Enron-Spam dataset](https://github.com/MWiechmann/enron_spam_data),
with exact-duplicate removal, a time-based split and a Streamlit demo.

## Results (test set)

At default thresholds (0.5 probability; 0 for the SVM decision function; at least 1 keyword for the baseline):

| Model               | Precision | Recall | F1     | PR-AUC |
|---------------------|-----------|--------|--------|--------|
| Keyword baseline    | 0.6538    | 0.5172 | 0.5775 | 0.5587 |
| Multinomial NB      | 0.9622    | 0.9698 | 0.9659 | 0.9971 |
| Logistic Regression | 0.9460    | 0.9873 | 0.9662 | 0.9958 |
| **Linear SVM**      | 0.9802    | 0.9863 | 0.9832 | **0.9980** |
| XGBoost             | 0.8117    | 0.9790 | 0.8875 | 0.9790 |

At the threshold that keeps the false positive rate (ham marked as spam) under 1%:

| Model               | Threshold | FPR    | Precision | Recall |
|---------------------|-----------|--------|-----------|--------|
| Linear SVM (best)   | 0.1738    | 0.0099 | 0.9892    | 0.9735 |
| Logistic Regression | 0.6769    | 0.0099 | 0.9888    | 0.9402 |

Data: 33,716 raw rows. 51 were dropped as empty or with a bad date, leaving 33,665.
**3,528 exact duplicates were removed (10.48%)**, leaving 30,137.
Train has 24,109 rows and test has 6,028 (3,118 ham, 2,910 spam).

## How to run

```bash
pip install -r requirements.txt
python data.py      # downloads data/ (git-ignored), cleans, dedupes, splits
python train.py     # trains and evaluates the models, writes models/
pytest -q           # leakage checks
streamlit run app.py
```

The app only reads `models/` (7.7 MB, committed), so it runs on Streamlit Community Cloud
straight from the repo. It was tested locally on Python 3.12, so pick 3.12 in the Cloud app settings.
Keep `scikit-learn` pinned: the saved models must be loaded with the same version.

## Decisions and caveats

- **Per-class time split, not a single global date cut.** All ham comes from Enron mailboxes and
  ends on 2002-03-25. Most spam was collected later, in 2004 and 2005. Sorting everything by date
  and taking the newest 20% gave a test set of 100% spam (0 ham), where precision and false
  positive rate are meaningless. Keeping only dates where ham exists left just 45 spam emails.
  So the split is done per class: the oldest 80% of ham and the oldest 80% of spam train, and the
  newest 20% of each is the test set. No random split is used. The date test checks
  train <= test within each class.
- **Results are optimistic.** Ham and spam come from different sources and years, so the models
  may partly learn "Enron business email from 2000 vs. web spam from 2005" rather than spam as
  such. Expect lower scores on modern email.
- **The thresholds were picked on the test set**, which is the simplest reading of the brief.
  That makes the under-1% FPR numbers slightly optimistic. A cleaner setup would pick them on a
  separate validation time window.
- Best model = highest test PR-AUC (threshold-independent).
- Text = subject + " " + message, lowercased, with whitespace collapsed. Deduplication runs on
  this normalized text and keeps the earliest copy. It runs before the split, so no text appears
  in both train and test.
- Keyword baseline: counts how many words from a fixed list of 21 spam phrases ("free",
  "click here", "viagra", ...) the email contains, and predicts spam if there is at least one.
- TF-IDF has no `max_features` cap. The vocabulary is about 440k terms and `models/` is only
  7.7 MB, so a cap wasn't needed.
- `requirements.txt` uses `xgboost-cpu`. It is XGBoost's official CPU-only build (same
  `import xgboost`), and it avoids a ~200 MB GPU dependency.
- Error analysis (`models/errors.csv`): the 10 most confident false positives and false
  negatives of Linear SVM at its under-1% FPR threshold. Many false positives are marketing
  newsletters that Enron employees subscribed to, which the dataset labels as ham.
