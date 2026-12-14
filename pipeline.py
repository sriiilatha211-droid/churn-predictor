"""Shared data loading, feature engineering and preprocessing."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def find_data_file(data_dir="data"):
    """Return the first CSV found in the data folder."""
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV found in '{data_dir}/'. Download the IBM Telco Churn dataset "
            "from Kaggle and place it there."
        )
    return files[0]


def load_clean(path):
    """Load the raw CSV and fix known data problems."""
    df = pd.read_csv(path)
    # TotalCharges is text with blanks for brand-new customers (tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    if "Churn" in df.columns:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def add_features(df):
    """Create engineered features. Works on raw feature columns only."""
    df = df.copy()
    df["tenure_bucket"] = pd.cut(
        df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS
    ).astype(str)
    df["num_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    return df


def build_preprocessor(X):
    """Scale numeric columns, one-hot encode categorical ones."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
