# Spam email classifier (Enron-Spam)

TF-IDF + classic models on the [Enron-Spam dataset](https://github.com/MWiechmann/enron_spam_data),
with exact-duplicate removal, a time-based split and a Streamlit demo.

## Results (test set)

At default thresholds (0.5 probability; 0 for the SVM decision function; at least 1 keyword for
the baseline). `Val PR-AUC` is measured on the validation slice and is used to pick the best model.

| Model               | Precision | Recall | F1     | PR-AUC | Val PR-AUC |
|---------------------|-----------|--------|--------|--------|------------|
| Keyword baseline    | 0.6538    | 0.5172 | 0.5775 | 0.5587 | 0.6356     |
| Multinomial NB      | 0.9535    | 0.9663 | 0.9599 | 0.9963 | 0.9993     |
| Logistic Regression | 0.8863    | 0.9863 | 0.9336 | 0.9939 | 0.9977     |
| **Linear SVM**      | 0.9702    | 0.9835 | 0.9768 | 0.9966 | **0.9994** |
| XGBoost             | 0.7942    | 0.9749 | 0.8753 | 0.9772 | 0.9971     |

Each threshold is picked on validation as the lowest one whose false positive rate (ham marked as
spam) is under 1%, then applied unchanged to test:

| Model               | Threshold | Val FPR | Test FPR | Test precision | Test recall |
|---------------------|-----------|---------|----------|----------------|-------------|
| Linear SVM (best)   | 0.1766    | 0.0096  | 0.0154   | 0.9833         | 0.9735      |
| Logistic Regression | 0.6926    | 0.0096  | 0.0119   | 0.9865         | 0.9261      |

On test, the false positive rate rises to 1.2-1.5%, so a threshold tuned on older data does not
fully hold on newer email. This is likely drift over time, though it wasn't investigated further.

Data: 33,716 raw rows. 51 were dropped as empty or with a bad date, leaving 33,665.
**3,528 exact duplicates were removed (10.48%)**, leaving 30,137.
Train has 21,095 rows, validation 3,014 and test 6,028 (3,118 ham, 2,910 spam).

## How to run

```bash
pip install -r requirements.txt
python data.py      # downloads data/ (git-ignored), cleans, dedupes, splits
python train.py     # trains and evaluates the models, writes models/
pytest -q           # leakage checks
streamlit run app.py
```

The app only reads `models/` (6.8 MB, committed), so it runs on Streamlit Community Cloud
straight from the repo. It was tested locally on Python 3.12, so pick 3.12 in the Cloud app settings.
Keep `scikit-learn` pinned: the saved models must be loaded with the same version.

## Decisions and caveats

- **Per-class time split, not a single global date cut.** All ham comes from Enron mailboxes and
  ends on 2002-03-25. Most spam was collected later, in 2004 and 2005. Sorting everything by date
  and taking the newest 20% gave a test set of 100% spam (0 ham), where precision and false
  positive rate are meaningless. Keeping only dates where ham exists left just 45 spam emails.
  So the split is done per class, by date: the oldest 70% of ham and of spam train, the next
  10% is validation, and the newest 20% is test. No random split is used. The date test checks
  train <= validation <= test within each class.
- **Results are optimistic.** Ham and spam come from different sources and years, so the models
  may partly learn "Enron business email from 2000 vs. web spam from 2005" rather than spam as
  such. Expect lower scores on modern email.
- **Model choice and thresholds use validation only.** The best model has the highest
  validation PR-AUC, and thresholds are picked on validation. The test set is used once, for
  reporting. The models are trained on train only, not retrained on train + validation,
  because retraining would shift the scores and the chosen threshold would no longer apply.
- Text = subject + " " + message, lowercased, with whitespace collapsed. Deduplication runs on
  this normalized text and keeps the earliest copy. It runs before the split, so no text appears
  in more than one of train, validation and test.
- Keyword baseline: counts how many words from a fixed list of 21 spam phrases ("free",
  "click here", "viagra", ...) the email contains, and predicts spam if there is at least one.
- TF-IDF has no `max_features` cap. The vocabulary is about 394k terms and `models/` is only
  6.8 MB, so a cap wasn't needed.
- `requirements.txt` uses `xgboost-cpu`. It is XGBoost's official CPU-only build (same
  `import xgboost`), and it avoids a ~200 MB GPU dependency.
- Error analysis (`models/errors.csv`): the 10 most confident false positives and false
  negatives of Linear SVM at its validation-chosen threshold. Many false positives are marketing
  newsletters that Enron employees subscribed to, which the dataset labels as ham.

## Experiment: DistilBERT vs Linear SVM

`experiments/distilbert_kaggle.ipynb` fine-tunes `distilbert-base-uncased` (max 256 tokens, 2 epochs,
default `Trainer` settings, seed 42) on a Kaggle T4 GPU. It uses the same split and the same
threshold function as the SVM: it imports `train.py`, checks the split's fingerprints, and the
retrained SVM reproduces the numbers above. The run's output is in
`experiments/distilbert_results.json`.

Test set, with thresholds tuned on validation for FPR under 1%:

| Model      | Precision | Recall | Test FPR | False positives | Missed spam | Test PR-AUC | Val PR-AUC |
|------------|-----------|--------|----------|-----------------|-------------|-------------|------------|
| Linear SVM | 0.9833    | 0.9735 | 0.0154   | 48              | 77          | 0.9966      | 0.9994     |
| DistilBERT | 0.9892    | 0.9766 | 0.0099   | 31              | 68          | 0.9988      | 0.9992     |

Median latency per email, at batch size 1:

| Model      | Latency | Hardware              |
|------------|---------|-----------------------|
| Linear SVM | 0.65 ms | CPU                   |
| DistilBERT | 6.2 ms  | Tesla T4 GPU          |
| DistilBERT | 78 ms   | CPU, 4 threads        |

- DistilBERT made 35% fewer false positives. The two models disagree on 128 test emails; DistilBERT
  is right on 77 of them and the SVM on 51 (McNemar exact test, p = 0.027).
- DistilBERT's error is about half the SVM's on emails over 100 words, but higher on emails of 30
  words or fewer.
- Some of the SVM's wins come from its intercept: an email made only of unknown words scores
  above the SVM's threshold, so it is flagged as spam.
- Some of DistilBERT's wins are bounce messages, which this dataset labels as spam. That reflects
  the dataset's labelling, not general spam knowledge.
- Caveats: this is a single seed, and 30% of test emails were cut off at 256 tokens. The
  project's selection rule (validation PR-AUC) still prefers the SVM, because the two models'
  validation scores are too close to separate. DistilBERT only wins on test.
- The app keeps Logistic Regression, because DistilBERT would be about 120× slower per email on
  CPU and would need PyTorch.
- `python experiments/disagreements.py` lists the emails where the two models disagree
  (it reads `experiments/output/test_predictions.csv`).
