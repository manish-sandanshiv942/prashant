"""
src/ml_models.py
================
The machine-learning layer: a catalogue of regression algorithms, a single
training routine, evaluation metrics, and a multi-model benchmark.

Algorithms (all driven by the 100-parameter feature table):

    Tree ensembles      Random Forest, Extra Trees, Gradient Boosting,
                        Hist Gradient Boosting, Decision Tree
    Linear family       Linear, Ridge, Lasso, Elastic Net
    Distance / kernel   K-Nearest Neighbors, Support Vector Regression
    Neural network      MLP (multi-layer perceptron)

Models that are scale-sensitive (KNN, SVR, MLP, linear family) are wrapped in a
StandardScaler pipeline so the 100 features (which span very different units)
are put on a common footing.  XGBoost / LightGBM are added automatically *iff*
they are installed, otherwise they are silently skipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config

RS = config.RANDOM_STATE


def _scaled(estimator) -> Pipeline:
    """Wrap a scale-sensitive estimator in a StandardScaler pipeline."""
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def build_model_catalogue() -> dict:
    """Return {display_name: factory()} for every available algorithm."""
    catalogue = {
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=200, max_depth=None, random_state=RS, n_jobs=-1),
        "Extra Trees": lambda: ExtraTreesRegressor(
            n_estimators=200, random_state=RS, n_jobs=-1),
        "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=RS),
        "Hist Gradient Boosting": lambda: HistGradientBoostingRegressor(
            max_iter=300, random_state=RS),
        "Decision Tree": lambda: DecisionTreeRegressor(max_depth=12, random_state=RS),
        "Linear Regression": lambda: _scaled(LinearRegression()),
        "Ridge": lambda: _scaled(Ridge(alpha=1.0, random_state=RS)),
        "Lasso": lambda: _scaled(Lasso(alpha=0.01, max_iter=5000, random_state=RS)),
        "Elastic Net": lambda: _scaled(
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=RS)),
        "K-Nearest Neighbors": lambda: _scaled(KNeighborsRegressor(n_neighbors=12)),
        "Support Vector Regression": lambda: _scaled(
            SVR(kernel="rbf", C=20.0, epsilon=0.5)),
        "Neural Net (MLP)": lambda: _scaled(MLPRegressor(
            hidden_layer_sizes=(128, 64), activation="relu", max_iter=400,
            early_stopping=True, random_state=RS)),
    }

    # Optional gradient-boosting libraries, only if installed.
    try:
        from xgboost import XGBRegressor
        catalogue["XGBoost"] = lambda: XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=7,
            subsample=0.9, colsample_bytree=0.9, random_state=RS, n_jobs=-1)
    except Exception:
        pass
    try:
        from lightgbm import LGBMRegressor
        catalogue["LightGBM"] = lambda: LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=48,
            subsample=0.9, random_state=RS, n_jobs=-1, verbose=-1)
    except Exception:
        pass

    return catalogue


MODEL_CATALOGUE = build_model_catalogue()
MODEL_NAMES = list(MODEL_CATALOGUE.keys())


@dataclass
class TrainResult:
    model: object
    model_name: str
    target: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: np.ndarray
    metrics: dict


def _metrics(y_true, y_pred) -> dict:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mean_actual": float(np.mean(y_true)),
    }


def train_model(df: pd.DataFrame, target: str, model_name: str,
                test_size: float = 0.2) -> TrainResult:
    """Train one algorithm on the 100 features to predict one target."""
    X = df[config.FEATURES]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RS)

    model = MODEL_CATALOGUE[model_name]()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return TrainResult(
        model=model, model_name=model_name, target=target,
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        y_pred=y_pred, metrics=_metrics(y_test, y_pred),
    )


def benchmark_models(df: pd.DataFrame, target: str,
                     model_names: list[str] | None = None,
                     test_size: float = 0.2) -> pd.DataFrame:
    """
    Train every (selected) algorithm on a target and return a leaderboard
    sorted by R^2 descending.  Failures are reported as NaN rows rather than
    crashing the whole benchmark.
    """
    names = model_names or MODEL_NAMES
    rows = []
    for name in names:
        try:
            res = train_model(df, target, name, test_size=test_size)
            rows.append({
                "Model": name,
                "R2": res.metrics["r2"],
                "R2_pct": res.metrics["r2"] * 100.0,
                "MAE": res.metrics["mae"],
                "RMSE": res.metrics["rmse"],
            })
        except Exception as exc:                       # keep going
            rows.append({"Model": name, "R2": np.nan, "R2_pct": np.nan,
                         "MAE": np.nan, "RMSE": np.nan, "Error": str(exc)})
    out = pd.DataFrame(rows).sort_values("R2", ascending=False, na_position="last")
    return out.reset_index(drop=True)
