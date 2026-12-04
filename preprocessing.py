"""Shared preprocessing for the credit-default project.

Kept in its own module so that the notebook (training) and the Streamlit
app (prediction) use exactly the same cleaning and transformation code,
and so the saved pipeline can be loaded with joblib in app.py.
"""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
NUM_COLS = ["LIMIT_BAL", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS
FEATURES = ["LIMIT_BAL"] + CAT_COLS + ["AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS


def clean_codes(X):
    """Step 1 - Cleaning: recode undocumented category codes.

    EDUCATION: documented codes are 1=graduate school, 2=university,
    3=high school, 4=others. Codes 0, 5 and 6 are undocumented -> 4 (others).
    MARRIAGE: documented codes are 1=married, 2=single, 3=others.
    Code 0 is undocumented -> 3 (others).
    """
    X = X.copy()
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    return X


def build_preprocessor():
    """Steps 2 and 3 - Encoding (one-hot) and Feature Scaling (standardise)."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )


def make_pipeline(model):
    """Full pipeline: clean -> encode + scale -> model.

    Because every step lives inside one Pipeline, each step is fitted only on
    the training folds during cross-validation, which prevents data leakage.
    """
    return Pipeline(
        steps=[
            ("clean", FunctionTransformer(clean_codes)),
            ("prep", build_preprocessor()),
            ("model", model),
        ]
    )
