"""
model_pipeline.py
Business logic for the PACE classification pipeline.
No Streamlit imports — pure Python / scikit-learn / XGBoost.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier


# ---------------------------------------------------------------------------
# 1. Load & Clean
# ---------------------------------------------------------------------------

def load_and_clean(df: pd.DataFrame, target_col: str, text_col: str | None = None) -> pd.DataFrame:
    """
    Returns a cleaned DataFrame.

    Steps
    -----
    - Drop rows where target is null.
    - Drop duplicate rows.
    - Encode the target as integers (label-encoded in sorted order).
    - Optionally keep the text_col so engineer_features can derive text_length.
    - Encode remaining object / category columns with get_dummies (drop_first=True).
    - Drop high-cardinality ID-like columns (all unique string values).
    """
    df = df.copy()

    # Drop rows with missing target
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    # Drop duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # Encode the target column to integer labels
    classes = sorted(df[target_col].astype(str).unique())
    df[target_col] = df[target_col].astype(str).map({c: i for i, c in enumerate(classes)})

    # Drop columns that look like row-IDs (all unique, non-numeric)
    id_cols = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if col == target_col or col == text_col:
            continue
        if df[col].nunique() == len(df):
            id_cols.append(col)
    if id_cols:
        df = df.drop(columns=id_cols)

    # Dummy-encode remaining categoricals (excluding text_col which stays as-is)
    cat_cols = [
        c for c in df.select_dtypes(include=["object", "category"]).columns
        if c != target_col and c != text_col
    ]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

    return df


# ---------------------------------------------------------------------------
# 2. Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame, text_col: str | None = None) -> pd.DataFrame:
    """
    Returns df with an additional `text_length` column (character count)
    when text_col is provided. The original text_col is then dropped so it
    is not passed to the model.
    """
    df = df.copy()
    if text_col and text_col in df.columns:
        df["text_length"] = df[text_col].fillna("").astype(str).str.len()
        df = df.drop(columns=[text_col])
    return df


# ---------------------------------------------------------------------------
# 3. Train / Validation / Test splits
# ---------------------------------------------------------------------------

def prepare_splits(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 42,
):
    """
    Stratified 3-way split.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    # First carve off the test set
    X_tr, X_test, y_tr, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    # From the remainder, carve off validation
    # val_size is a fraction of the full dataset, so adjust relative size
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr, y_tr, test_size=relative_val, stratify=y_tr, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# 4. Train Random Forest
# ---------------------------------------------------------------------------

def train_rf(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict | None = None,
    cv: int = 5,
    n_jobs: int = -1,
) -> GridSearchCV:
    """
    Fits a GridSearchCV over RandomForestClassifier.
    Primary scoring metric: recall.

    Returns
    -------
    Fitted GridSearchCV object.
    """
    rf = RandomForestClassifier(random_state=42, n_jobs=n_jobs)
    param_grid = param_grid or {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_leaf": [1, 2],
    }
    scoring = ["accuracy", "precision", "recall", "f1"]
    rf_cv = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scoring,
        refit="recall",
        cv=cv,
        n_jobs=n_jobs,
    )
    rf_cv.fit(X_train, y_train)
    return rf_cv


# ---------------------------------------------------------------------------
# 5. Train XGBoost
# ---------------------------------------------------------------------------

def train_xgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict | None = None,
    cv: int = 5,
    n_jobs: int = -1,
) -> GridSearchCV:
    """
    Fits a GridSearchCV over XGBClassifier.
    Primary scoring metric: recall.

    Returns
    -------
    Fitted GridSearchCV object.
    """
    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=n_jobs,
        verbosity=0,
    )
    param_grid = param_grid or {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.1, 0.3],
    }
    scoring = ["accuracy", "precision", "recall", "f1"]
    xgb_cv = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        scoring=scoring,
        refit="recall",
        cv=cv,
        n_jobs=n_jobs,
    )
    xgb_cv.fit(X_train, y_train)
    return xgb_cv


# ---------------------------------------------------------------------------
# 6. Champion selection
# ---------------------------------------------------------------------------

def select_champion(
    rf_cv: GridSearchCV,
    xgb_cv: GridSearchCV,
    X_val: pd.DataFrame,
    y_val: pd.Series,
):
    """
    Compare RF and XGB on the validation set.
    Primary criterion: recall; tie-break: F1.

    Returns
    -------
    (name: str, model: estimator, metrics: dict)
    """
    candidates = {
        "Random Forest": rf_cv.best_estimator_,
        "XGBoost": xgb_cv.best_estimator_,
    }
    results = {}
    for name, model in candidates.items():
        y_pred = model.predict(X_val)
        results[name] = {
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "y_pred": y_pred,
        }

    # Rank by recall, then f1
    ranked = sorted(
        results.items(),
        key=lambda kv: (kv[1]["recall"], kv[1]["f1"]),
        reverse=True,
    )
    champion_name, champion_metrics = ranked[0]
    champion_model = candidates[champion_name]

    # Attach CV scores for display
    rf_cv_res = pd.DataFrame(rf_cv.cv_results_)
    xgb_cv_res = pd.DataFrame(xgb_cv.cv_results_)
    cv_scores = {
        "Random Forest": {
            "cv_recall": rf_cv.best_score_,
            "cv_f1": float(rf_cv_res.loc[rf_cv.best_index_, "mean_test_f1"]),
            "cv_precision": float(rf_cv_res.loc[rf_cv.best_index_, "mean_test_precision"]),
            "cv_accuracy": float(rf_cv_res.loc[rf_cv.best_index_, "mean_test_accuracy"]),
            "best_params": rf_cv.best_params_,
        },
        "XGBoost": {
            "cv_recall": xgb_cv.best_score_,
            "cv_f1": float(xgb_cv_res.loc[xgb_cv.best_index_, "mean_test_f1"]),
            "cv_precision": float(xgb_cv_res.loc[xgb_cv.best_index_, "mean_test_precision"]),
            "cv_accuracy": float(xgb_cv_res.loc[xgb_cv.best_index_, "mean_test_accuracy"]),
            "best_params": xgb_cv.best_params_,
        },
    }

    return champion_name, champion_model, results, cv_scores


# ---------------------------------------------------------------------------
# 7. Test-set evaluation
# ---------------------------------------------------------------------------

def evaluate_on_test(champion_model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Evaluate the champion model on the held-out test set.

    Returns
    -------
    dict with keys: accuracy, recall, precision, f1,
                    confusion_matrix (ndarray), classification_report (str), y_pred (ndarray)
    """
    y_pred = champion_model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "y_pred": y_pred,
    }
