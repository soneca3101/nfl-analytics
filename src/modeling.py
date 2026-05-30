"""
modeling.py
===========
Machine-learning training, evaluation, and persistence layer.

Models implemented
------------------
1. Game outcome classifier  (binary: home_win)
2. Home score regressor
3. Away score regressor
4. Point differential regressor

Algorithms
----------
- Logistic Regression (baseline)
- Random Forest
- Gradient Boosting (sklearn)
- XGBoost
- LightGBM (optional)

Temporal cross-validation is used to respect the time-series nature of
NFL data (no future data leakage into past seasons).

Author: <your-name>
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

from feature_engineering import FEATURE_COLS, TARGET_OUTCOME, TARGET_SCORE_H, TARGET_SCORE_A

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5   # temporal CV folds


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #

def prepare_data(
    feature_df: pd.DataFrame,
    target: str,
    seasons_train: Optional[List[int]] = None,
    seasons_test: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Split feature_df into train / test by season.

    Parameters
    ----------
    feature_df      : modelling frame from feature_engineering.build_model_features
    target          : column name of the prediction target
    seasons_train   : list of seasons for training (default: all but last 2)
    seasons_test    : list of seasons for test    (default: last 2)

    Returns
    -------
    X_train, y_train, X_test, y_test
    """
    df = feature_df.dropna(subset=FEATURE_COLS + [target]).copy()

    all_seasons = sorted(df["season"].unique())
    if seasons_test is None:
        seasons_test = all_seasons[-2:]
    if seasons_train is None:
        seasons_train = [s for s in all_seasons if s not in seasons_test]

    train = df[df["season"].isin(seasons_train)]
    test = df[df["season"].isin(seasons_test)]

    avail_features = [c for c in FEATURE_COLS if c in df.columns]

    X_train = train[avail_features]
    y_train = train[target]
    X_test = test[avail_features]
    y_test = test[target]

    logger.info(
        "Train: %d rows (%s) | Test: %d rows (%s)",
        len(X_train), seasons_train, len(X_test), seasons_test,
    )
    return X_train, y_train, X_test, y_test


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #

def _get_classifiers() -> Dict[str, Pipeline]:
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.1, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("clf", GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )),
        ]),
    }
    if XGB_AVAILABLE:
        models["XGBoost"] = Pipeline([
            ("clf", xgb.XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                use_label_encoder=False, eval_metric="logloss",
                random_state=42, n_jobs=-1,
            )),
        ])
    if LGB_AVAILABLE:
        models["LightGBM"] = Pipeline([
            ("clf", lgb.LGBMClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ])
    return models


def _get_regressors() -> Dict[str, Pipeline]:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    models = {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1.0)),
        ]),
        "Random Forest": Pipeline([
            ("reg", RandomForestRegressor(
                n_estimators=300, max_depth=6, min_samples_leaf=5,
                random_state=42, n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("reg", GradientBoostingRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )),
        ]),
    }
    if XGB_AVAILABLE:
        from xgboost import XGBRegressor
        models["XGBoost"] = Pipeline([
            ("reg", XGBRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1,
            )),
        ])
    return models


# --------------------------------------------------------------------------- #
# Training & evaluation
# --------------------------------------------------------------------------- #

def evaluate_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Train all classifiers; evaluate on held-out test set.

    Returns
    -------
    metrics_df : pd.DataFrame   — one row per model with classification metrics
    trained    : dict           — {model_name: fitted_pipeline}
    """
    models = _get_classifiers()
    records = []
    trained = {}

    for name, pipe in models.items():
        logger.info("Training classifier: %s …", name)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        rec = {
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan,
        }
        records.append(rec)
        trained[name] = pipe
        logger.info("  %s → Acc=%.3f | AUC=%.3f", name, rec["accuracy"], rec["roc_auc"])

    metrics_df = pd.DataFrame(records).sort_values("roc_auc", ascending=False)
    return metrics_df, trained


def evaluate_regressors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    label: str = "target",
) -> Tuple[pd.DataFrame, Dict]:
    """
    Train all regressors; evaluate on held-out test set.
    """
    models = _get_regressors()
    records = []
    trained = {}

    for name, pipe in models.items():
        logger.info("Training regressor (%s): %s …", label, name)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        rec = {"model": name, "RMSE": rmse, "MAE": mae}
        records.append(rec)
        trained[name] = pipe
        logger.info("  %s → RMSE=%.2f | MAE=%.2f", name, rmse, mae)

    metrics_df = pd.DataFrame(records).sort_values("RMSE")
    return metrics_df, trained


# --------------------------------------------------------------------------- #
# Feature importance
# --------------------------------------------------------------------------- #

def get_feature_importance(
    pipe: Pipeline,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Extract feature importances from a trained pipeline.
    Works for tree-based models and logistic regression.
    """
    clf = pipe[-1]           # last step of pipeline
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        imp = np.abs(clf.coef_[0])
    else:
        raise ValueError(f"Cannot extract importances from {type(clf).__name__}")

    return (
        pd.DataFrame({"feature": feature_names, "importance": imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #

def save_model(pipe: Pipeline, name: str) -> Path:
    """Persist a fitted pipeline to disk via pickle."""
    path = MODEL_DIR / f"{name.replace(' ', '_').lower()}.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    logger.info("Model saved → %s", path)
    return path


def load_model(name: str) -> Pipeline:
    """Load a persisted pipeline."""
    path = MODEL_DIR / f"{name.replace(' ', '_').lower()}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------- #
# Temporal CV helper
# --------------------------------------------------------------------------- #

def temporal_cv_scores(
    pipe,
    feature_df: pd.DataFrame,
    target: str,
    task: str = "classification",
) -> pd.DataFrame:
    """
    Perform walk-forward temporal cross-validation by season.

    Each fold uses all seasons up to fold k as training,
    season k+1 as validation — mimicking real-world deployment.
    """
    df = feature_df.dropna(subset=FEATURE_COLS + [target]).copy()
    avail_features = [c for c in FEATURE_COLS if c in df.columns]
    seasons = sorted(df["season"].unique())

    records = []
    for i in range(2, len(seasons)):   # need at least 2 seasons for training
        train_seasons = seasons[:i]
        val_season = seasons[i]
        train = df[df["season"].isin(train_seasons)]
        val = df[df["season"] == val_season]

        X_tr, y_tr = train[avail_features], train[target]
        X_val, y_val = val[avail_features], val[target]

        pipe.fit(X_tr, y_tr)

        if task == "classification":
            y_pred = pipe.predict(X_val)
            y_prob = pipe.predict_proba(X_val)[:, 1]
            records.append({
                "val_season": val_season,
                "accuracy": accuracy_score(y_val, y_pred),
                "roc_auc": roc_auc_score(y_val, y_prob),
                "f1": f1_score(y_val, y_pred, zero_division=0),
            })
        else:
            y_pred = pipe.predict(X_val)
            records.append({
                "val_season": val_season,
                "RMSE": np.sqrt(mean_squared_error(y_val, y_pred)),
                "MAE": mean_absolute_error(y_val, y_pred),
            })

    return pd.DataFrame(records)