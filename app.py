"""Streamlit spam classifier demo. Reads only saved files from models/."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
LR = "Logistic Regression"


@st.cache_resource
def load_models():
    vec = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    lr = joblib.load(os.path.join(MODELS_DIR, "lr.joblib"))
    return vec, lr, vec.get_feature_names_out(), lr.coef_[0]


@st.cache_data
def load_reports():
    with open(os.path.join(MODELS_DIR, "stats.json")) as f:
        stats = json.load(f)
    results = pd.read_csv(os.path.join(MODELS_DIR, "results.csv"))
    errors = pd.read_csv(os.path.join(MODELS_DIR, "errors.csv"))
    return stats, results, errors


vec, lr, terms, coef = load_models()
stats, results, errors = load_reports()
best = stats["best_model"]
lr_t, best_t = stats["thresholds"][LR], stats["thresholds"][best]

st.title("Spam email classifier")
try_tab, results_tab = st.tabs(["Try it", "Results"])

with try_tab:
    text = st.text_area("Paste an email (subject and body)", height=250)
    if text.strip():
        x = vec.transform([text])
        p = lr.predict_proba(x)[0, 1]
        is_spam = p >= lr_t["threshold"]
        st.metric("Spam probability (Logistic Regression)", f"{p:.1%}")
        st.markdown(f"Decision: **{'SPAM' if is_spam else 'HAM'}** "
                    f"(threshold {lr_t['threshold']:.3f}, chosen on validation data for false positive rate under 1%)")
        idx = x.nonzero()[1]
        idx = idx[coef[idx] > 0]
        top = idx[np.argsort(coef[idx])[::-1][:10]]
        st.subheader("Top spam-weighted terms in this email")
        if len(top):
            st.table(pd.DataFrame({"term": terms[top], "LR weight": coef[top].round(3)}))
        else:
            st.write("No terms with positive spam weight found.")
    st.caption(f"Test set at validation-chosen thresholds: {LR} precision {lr_t['precision']:.3f}, "
               f"recall {lr_t['recall']:.3f} vs best model ({best}) precision "
               f"{best_t['precision']:.3f}, recall {best_t['recall']:.3f}.")

with results_tab:
    st.subheader("Test set results (default thresholds)")
    st.dataframe(results, hide_index=True)
    st.caption("val_pr_auc is on validation and picks the best model; other columns are on test.")
    st.subheader("Data")
    st.write(f"Duplicates removed: {stats['duplicates_removed']} of "
             f"{stats['rows_before_dedupe']} rows ({stats['duplicates_removed_pct']}%)")
    st.write("Time split per class: oldest 70% of ham and of spam train, next 10% validation, newest 20% test.")
    st.dataframe(pd.DataFrame(stats["split"]).T)
    st.subheader("Thresholds chosen on validation for FPR under 1%, applied to test")
    st.dataframe(pd.DataFrame(stats["thresholds"]).T.round(4))
    st.subheader(f"Misclassified test emails ({best})")
    st.dataframe(errors, hide_index=True)
