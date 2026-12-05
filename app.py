"""Stanbic Bank (case-study client) - Credit Default Check (CS4232 Track A, Task 5).

Run locally:   streamlit run app.py
Needs in the same folder: model.joblib, preprocessing.py
"""
import joblib
import pandas as pd
import streamlit as st

import preprocessing  # noqa: F401  (needed so joblib can rebuild the saved pipeline)
"""Stanbic Bank (case-study client) - Credit Default Check (CS4232 Track A, Task 5).

Run locally:   streamlit run app.py
Needs in the same folder: model.joblib, preprocessing.py
"""
import joblib
import pandas as pd
import streamlit as st

import preprocessing  # noqa: F401  (needed so joblib can rebuild the saved pipeline)

st.set_page_config(page_title="Stanbic Bank - Credit Default Check", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


bundle = load_model()
model, threshold, features = bundle["pipeline"], bundle["threshold"], bundle["features"]

st.markdown("<h1 style='color:#0033A1;'>Stanbic Bank: Credit Default Check</h1>", unsafe_allow_html=True)
st.write("Enter a customer's details to estimate the chance they miss next month's repayment.")
st.caption("Student project (CS4232 Machine Learning) using Stanbic Bank as a case-study client. Not an official Stanbic Bank tool.")

PAY_OPTIONS = {
    -2: "-2: No consumption / no balance", -1: "-1: Paid in full", 0: "0: Paid minimum (revolving)",
    1: "1: 1 month late", 2: "2: 2 months late", 3: "3: 3 months late", 4: "4: 4 months late",
    5: "5: 5 months late", 6: "6: 6 months late", 7: "7: 7 months late", 8: "8: 8+ months late",
}
MONTHS = ["Last month", "2 months ago", "3 months ago", "4 months ago", "5 months ago", "6 months ago"]

with st.form("borrower"):
    st.subheader("1. Borrower profile")
    c1, c2 = st.columns(2)
    limit_bal = c1.number_input("Credit limit (LIMIT_BAL)", 0, 1_000_000, 50_000, step=10_000)
    age = c2.number_input("Age", 18, 100, 35)
    sex = c1.selectbox("Sex", [1, 2], format_func=lambda v: {1: "Male", 2: "Female"}[v], index=1)
    marriage = c2.selectbox("Marital status", [1, 2, 3],
                            format_func=lambda v: {1: "Married", 2: "Single", 3: "Other"}[v])
    education = st.selectbox("Education", [1, 2, 3, 4], index=1,
                             format_func=lambda v: {1: "Graduate school", 2: "University",
                                                    3: "High school", 4: "Other"}[v])

    st.subheader("2. Repayment status")
    pay = {}
    cols = st.columns(3)
    for i, (col, m) in enumerate(zip(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], MONTHS)):
        pay[col] = cols[i % 3].selectbox(m, list(PAY_OPTIONS), index=2,
                                         format_func=lambda v: PAY_OPTIONS[v], key=col)

    with st.expander("3. Bill amounts (owed on each statement)", expanded=False):
        cols = st.columns(3)
        bills = {f"BILL_AMT{i+1}": cols[i % 3].number_input(m, -200_000, 1_000_000, 20_000, step=1_000,
                                                            key=f"b{i}") for i, m in enumerate(MONTHS)}
    with st.expander("4. Payment amounts (actually paid)", expanded=False):
        cols = st.columns(3)
        pays = {f"PAY_AMT{i+1}": cols[i % 3].number_input(m, 0, 1_000_000, 2_000, step=500,
                                                          key=f"p{i}") for i, m in enumerate(MONTHS)}

    submitted = st.form_submit_button("Predict default risk", type="primary", use_container_width=True)

if submitted:
    row = {"LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage,
           "AGE": age, **pay, **bills, **pays}
    X_new = pd.DataFrame([row])[features]
    prob = float(model.predict_proba(X_new)[0, 1])
    is_default = prob >= threshold

    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Probability of default next month", f"{prob:.1%}")
    c2.metric("Predicted class", "DEFAULT" if is_default else "WILL PAY")
    st.progress(min(prob, 1.0))
    if is_default:
        st.error("High risk. A loan officer should contact this customer.")
    else:
        st.success("Low risk. No action needed.")

with st.sidebar:
    st.header("Model details")
    tm = bundle.get("test_metrics", {})
    st.markdown(
        f"- **Model:** Random Forest\n"
        f"- **Decision threshold:** {threshold:.2f}\n"
        f"- **Test F1:** {tm.get('F1', float('nan')):.3f}\n"
        f"- **Test recall:** {tm.get('recall', float('nan')):.1%}\n"
        f"- **Test ROC-AUC:** {tm.get('ROC-AUC', float('nan')):.3f}"
    )
st.set_page_config(page_title="Stanbic Bank - Credit Default Check", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


bundle = load_model()
model, threshold, features = bundle["pipeline"], bundle["threshold"], bundle["features"]

st.title("Stanbic Bank: Credit Default Check")
st.write("Enter a customer's details to estimate the chance they miss next month's repayment.")
st.caption("Student project (CS4232 Machine Learning) using Stanbic Bank as a case-study client. Not an official Stanbic Bank tool.")

PAY_OPTIONS = {
    -2: "-2: No consumption / no balance", -1: "-1: Paid in full", 0: "0: Paid minimum (revolving)",
    1: "1: 1 month late", 2: "2: 2 months late", 3: "3: 3 months late", 4: "4: 4 months late",
    5: "5: 5 months late", 6: "6: 6 months late", 7: "7: 7 months late", 8: "8: 8+ months late",
}
MONTHS = ["Last month", "2 months ago", "3 months ago", "4 months ago", "5 months ago", "6 months ago"]

with st.form("borrower"):
    st.subheader("1. Borrower profile")
    c1, c2 = st.columns(2)
    limit_bal = c1.number_input("Credit limit (LIMIT_BAL)", 0, 1_000_000, 50_000, step=10_000)
    age = c2.number_input("Age", 18, 100, 35)
    sex = c1.selectbox("Sex", [1, 2], format_func=lambda v: {1: "Male", 2: "Female"}[v], index=1)
    marriage = c2.selectbox("Marital status", [1, 2, 3],
                            format_func=lambda v: {1: "Married", 2: "Single", 3: "Other"}[v])
    education = st.selectbox("Education", [1, 2, 3, 4], index=1,
                             format_func=lambda v: {1: "Graduate school", 2: "University",
                                                    3: "High school", 4: "Other"}[v])

    st.subheader("2. Repayment status")
    pay = {}
    cols = st.columns(3)
    for i, (col, m) in enumerate(zip(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], MONTHS)):
        pay[col] = cols[i % 3].selectbox(m, list(PAY_OPTIONS), index=2,
                                         format_func=lambda v: PAY_OPTIONS[v], key=col)

    with st.expander("3. Bill amounts (owed on each statement)", expanded=False):
        cols = st.columns(3)
        bills = {f"BILL_AMT{i+1}": cols[i % 3].number_input(m, -200_000, 1_000_000, 20_000, step=1_000,
                                                            key=f"b{i}") for i, m in enumerate(MONTHS)}
    with st.expander("4. Payment amounts (actually paid)", expanded=False):
        cols = st.columns(3)
        pays = {f"PAY_AMT{i+1}": cols[i % 3].number_input(m, 0, 1_000_000, 2_000, step=500,
                                                          key=f"p{i}") for i, m in enumerate(MONTHS)}

    submitted = st.form_submit_button("Predict default risk", type="primary", use_container_width=True)

if submitted:
    row = {"LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage,
           "AGE": age, **pay, **bills, **pays}
    X_new = pd.DataFrame([row])[features]
    prob = float(model.predict_proba(X_new)[0, 1])
    is_default = prob >= threshold

    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Probability of default next month", f"{prob:.1%}")
    c2.metric("Predicted class", "DEFAULT" if is_default else "WILL PAY")
    st.progress(min(prob, 1.0))
    if is_default:
        st.error("High risk. A loan officer should contact this customer.")
    else:
        st.success("Low risk. No action needed.")

with st.sidebar:
    st.header("Model details")
    tm = bundle.get("test_metrics", {})
    st.markdown(
        f"- **Model:** Random Forest\n"
        f"- **Decision threshold:** {threshold:.2f}\n"
        f"- **Test F1:** {tm.get('F1', float('nan')):.3f}\n"
        f"- **Test recall:** {tm.get('recall', float('nan')):.1%}\n"
        f"- **Test ROC-AUC:** {tm.get('ROC-AUC', float('nan')):.3f}"
    )
