"""Automatic baseline modelling: compares several models with cross-validation."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .profiling import detect_task, infer_column_type


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list, list]:
    types = {c: infer_column_type(X[c]) for c in X.columns}
    num = [c for c, t in types.items() if t in ("numeric", "boolean") and pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c, t in types.items() if t in ("categorical", "boolean") and c not in num
           and X[c].nunique() <= 50]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5))]), cat),
    ])
    return pre, num, cat


def run_baselines(df: pd.DataFrame, target: str, folds: int = 5, seed: int = 42,
                  exclude: list | None = None) -> dict:
    """Train and cross-validate baseline models; return a leaderboard and feature importance."""
    data = df.dropna(subset=[target]).copy()
    if len(data) > 20000:  # keep the app fast on large uploads
        data = data.sample(20000, random_state=seed)
    y = data[target]
    X = data.drop(columns=[target] + [c for c in (exclude or []) if c in data.columns and c != target])
    task = detect_task(y)
    pre, num, cat = build_preprocessor(X)
    if not num and not cat:
        raise ValueError("No usable numeric or categorical feature columns were found.")
    X = X[num + cat]

    if task == "classification":
        y = pd.Series(pd.factorize(y.astype(str), sort=True)[0], index=y.index)
        min_class = y.value_counts().min()
        k = int(max(2, min(folds, min_class)))
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        models = {
            "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                    random_state=seed, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        }
        scoring = {"macro_f1": "f1_macro", "accuracy": "accuracy"}
        primary = "macro_f1"
    else:
        k = folds
        cv = KFold(n_splits=k, shuffle=True, random_state=seed)
        models = {
            "Baseline (mean)": DummyRegressor(),
            "Ridge Regression": Ridge(),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
        }
        scoring = {"r2": "r2", "mae": "neg_mean_absolute_error"}
        primary = "r2"

    rows = []
    for name, model in models.items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        t0 = time.time()
        res = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
        row = {"model": name}
        for m in scoring:
            vals = res[f"test_{m}"]
            if m == "mae":
                vals = -vals
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals))
        row["fit_seconds"] = round(time.time() - t0, 2)
        rows.append(row)
    board = pd.DataFrame(rows).sort_values(f"{primary}_mean", ascending=False).reset_index(drop=True)

    # Feature importance of the best non-dummy model on a held-out split
    best_name = next(n for n in board["model"] if not n.startswith("Baseline"))
    best = Pipeline([("pre", pre), ("model", models[best_name])])
    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=strat)
    best.fit(Xtr, ytr)
    pi = permutation_importance(best, Xte, yte, n_repeats=5, random_state=seed,
                                scoring="f1_macro" if task == "classification" else "r2")
    importance = (pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                                "std": pi.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))
    return {"task": task, "folds": k, "primary_metric": primary, "leaderboard": board,
            "best_model": best_name, "importance": importance,
            "n_rows_used": len(data), "features_used": num + cat}
