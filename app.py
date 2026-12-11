"""Streamlit spam classifier demo. Reads only saved files from models/."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
LR = "Logistic Regression"
SPAM_EXAMPLE = ("Congratulations! You are a WINNER. Click here to claim your FREE cash prize. "
                "Limited time offer, act now! Cheap meds and pills, 100% guaranteed. Unsubscribe here.")
HAM_EXAMPLE = ("Hi Vince, attached is the gas trading report for tomorrow's meeting. "
               "Can you review the numbers for the east desk before 10am? Thanks, Sally")
PCT = {"min_value": 0, "max_value": 100, "format": "%.1f%%"}

st.set_page_config(page_title="Spam Email Classifier", page_icon="📧", layout="wide")


def models_version():
    """Changes whenever a file in models/ changes. Passed to the cached loaders so a redeploy
    with new files reloads them instead of serving the previous version from cache."""
    return tuple((f, s.st_mtime_ns, s.st_size) for f in sorted(os.listdir(MODELS_DIR))
                 for s in [os.stat(os.path.join(MODELS_DIR, f))])


@st.cache_resource(max_entries=1)
def load_models(version):
    vec = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    lr = joblib.load(os.path.join(MODELS_DIR, "lr.joblib"))
    return vec, lr, vec.get_feature_names_out(), lr.coef_[0]


@st.cache_data(max_entries=1)
def load_reports(version):
    with open(os.path.join(MODELS_DIR, "stats.json")) as f:
        stats = json.load(f)
    results = pd.read_csv(os.path.join(MODELS_DIR, "results.csv"))
    errors = pd.read_csv(os.path.join(MODELS_DIR, "errors.csv"))
    return stats, results, errors


def set_email(text):
    st.session_state.email = text


version = models_version()
vec, lr, terms, coef = load_models(version)
stats, results, errors = load_reports(version)
best = stats["best_model"]
lr_t, best_t = stats["thresholds"][LR], stats["thresholds"][best]

st.title("📧 Spam Email Classifier")
st.caption(f"Paste an email to see how likely it is to be spam and which words drove the score. "
           f"Trained on {stats['rows_after_dedupe']:,} deduplicated Enron-Spam emails (1999-2005).")
try_tab, results_tab = st.tabs(["Try it", "Results"])

with try_tab:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.text_area("Email subject and body", key="email", height=280,
                     placeholder="Paste an email here, or load an example below...")
        b1, b2, b3 = st.columns(3)
        b1.button("🚩 Spam example", on_click=set_email, args=(SPAM_EXAMPLE,), width="stretch")
        b2.button("✉️ Normal example", on_click=set_email, args=(HAM_EXAMPLE,), width="stretch")
        b3.button("Clear", on_click=set_email, args=("",), width="stretch")
    text = st.session_state.get("email", "")

    with right:
        if not text.strip():
            st.info("Paste an email or load an example to see the verdict.")
        else:
            x = vec.transform([text])
            p = lr.predict_proba(x)[0, 1]
            with st.container(border=True):
                if p >= lr_t["threshold"]:
                    st.error("### 🚫 Spam", icon=None)
                else:
                    st.success("### ✅ Not spam", icon=None)
                st.metric("Spam probability", f"{p:.1%}")
                st.progress(float(p))
                st.caption(f"Flagged as spam at {lr_t['threshold']:.1%} or higher, a cut-off chosen "
                           f"so that under 1% of normal emails are flagged on validation data.")

    if text.strip():
        idx = x.nonzero()[1]
        idx = idx[coef[idx] > 0]
        top = idx[np.argsort(coef[idx])[::-1][:10]]
        st.subheader("Words pushing this email toward spam")
        if len(top):
            st.dataframe(
                pd.DataFrame({"Word or phrase": terms[top], "Spam weight": coef[top]}),
                hide_index=True, width="stretch",
                column_config={"Spam weight": st.column_config.ProgressColumn(
                    min_value=0, max_value=float(coef.max()), format="%.2f")})
        else:
            st.write("None of the words in this email lean toward spam.")

    with st.expander("How to read this"):
        st.markdown(
            f"- The score comes from a **{LR}** model on word and two-word-phrase (TF-IDF) features.\n"
            f"- *Spam weight* is how strongly the model links a word to spam; only words found in "
            f"your email are listed.\n"
            f"- On unseen test emails, {LR} catches **{lr_t['recall']:.1%}** of spam with "
            f"**{lr_t['precision']:.1%}** precision. The best model, {best}, catches "
            f"**{best_t['recall']:.1%}** with **{best_t['precision']:.1%}** precision.\n"
            f"- The data is from 1999-2005, so modern emails may score less reliably.")

with results_tab:
    st.subheader(f"Best model: {best}")
    m = st.columns(4)
    m[0].metric("Test precision", f"{best_t['precision']:.1%}", border=True)
    m[1].metric("Test recall", f"{best_t['recall']:.1%}", border=True)
    m[2].metric("Test false positive rate", f"{best_t['test_fpr']:.2%}", border=True,
                help="Share of normal emails flagged as spam. Target was under 1% on validation.")
    m[3].metric("Duplicates removed", f"{stats['duplicates_removed']:,}",
                f"{stats['duplicates_removed_pct']}% of emails", delta_color="off", border=True)

    st.subheader("Model comparison")
    st.caption("Test set at each model's default threshold. Validation PR-AUC picks the best model.")
    table = results.set_index("model")
    table = (table * 100).rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1",
                                          "pr_auc": "PR-AUC", "val_pr_auc": "Validation PR-AUC"})
    st.dataframe(table, width="stretch",
                 column_config={c: st.column_config.ProgressColumn(c, **PCT) for c in table.columns})

    st.subheader("Thresholds for under 1% false positives")
    st.caption("Chosen on validation data, then applied unchanged to the test set.")
    th = pd.DataFrame(stats["thresholds"]).T
    th = th[["threshold", "val_fpr", "test_fpr", "precision", "recall"]].copy()
    th[["val_fpr", "test_fpr", "precision", "recall"]] *= 100
    th.columns = ["Threshold", "Validation FPR", "Test FPR", "Test precision", "Test recall"]
    pct_cols = {c: st.column_config.NumberColumn(c, format="%.2f%%") for c in th.columns[1:]}
    st.dataframe(th, width="stretch",
                 column_config={"Threshold": st.column_config.NumberColumn(format="%.3f"), **pct_cols})

    st.subheader("Data and time split")
    st.caption("Split by date within each class: oldest 70% train, next 10% validation, "
               "newest 20% test. No random shuffling.")
    split = pd.DataFrame(stats["split"]).T[["rows", "ham", "spam", "ham_dates", "spam_dates"]]
    split.index = ["Train", "Validation", "Test"]
    split.columns = ["Emails", "Ham", "Spam", "Ham dates", "Spam dates"]
    st.dataframe(split, width="stretch")

    st.subheader(f"Where {best} gets it wrong")
    kind = st.segmented_control("Show", ["False positives", "False negatives"],
                                default="False positives", label_visibility="collapsed")
    st.caption("False positive: normal email flagged as spam. False negative: spam that got through. "
               "Most confident mistakes first; text cut to 500 characters.")
    shown = errors[errors.error == (kind or "False positives").lower()[:-1]]
    st.dataframe(shown[["date", "score", "text"]], hide_index=True, width="stretch",
                 column_config={"date": "Date",
                                "score": st.column_config.NumberColumn("Model score", format="%.3f"),
                                "text": st.column_config.TextColumn("Email", width="large")})
